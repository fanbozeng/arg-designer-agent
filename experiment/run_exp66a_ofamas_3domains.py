"""EXP-66A: OFA-MAS (WWW 2026) Remaining 3-Domain Completion (MBPP+, AQuA-RAT, HotpotQA).

Completes the FULL 5-domain 996-task evaluation for OFA-MAS (WWW 2026) by preserving completed
EXP-65A results (HumanEval+ 124, MMLU-Pro 160) and running:
- MBPP+ (338 Held-Out, official EvalPlus Strict Plus with aligned `assert` parser)
- AQuA-RAT (214 Held-Out, exact choice accuracy)
- HotpotQA (160 Held-Out, official EM & F1 under aligned native `HotpotQAPromptSet`)

Stage 1/2 pretraining (1,031 official graphs) + Stage 3 5-domain fine-tuning (507 first-40-task
cold-start graphs, adapting role embeddings cleanly for all roles including Lawyer/Economist/Programmer)
runs 100% locally on CPU (0 training API calls).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = REPO_ROOT.parent.parent
OFA_ROOT = WORK_ROOT / "OFA-MAS-main"
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"

if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["LLM_TEMPERATURE"] = "1.0"

_OrigROP = torch.optim.lr_scheduler.ReduceLROnPlateau


class _CompatROP(_OrigROP):
    def __init__(self, *args, verbose=False, **kwargs):
        super().__init__(*args, **kwargs)


torch.optim.lr_scheduler.ReduceLROnPlateau = _CompatROP

sys.path.insert(0, str(OFA_ROOT))
import experiment as _exp_pkg
from experiment.OFA.model_ofa import OFAModel
from experiment.OFA.train_ofa import train as train_ofa_model
from experiment.OFA.uni_role import ROLE_DESCRIPTION as OFA_ROLES
sys.path.remove(str(OFA_ROOT))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_exp_pkg.__path__.insert(0, str(REPO_ROOT / "experiment"))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp65a_ofamas_pilot import load_ofa_pretrain_graphs, make_ofa_args
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    HotpotQAPromptSet,
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)

# Extended universal role dictionary (OFA_ROLES + 3 extra MMLU roles present in AQuA/HotpotQA cold-start)
EXTENDED_OFA_ROLES: Dict[str, str] = dict(OFA_ROLES)
for _r, _desc in MMLU_ROLES.items():
    if _r not in EXTENDED_OFA_ROLES:
        EXTENDED_OFA_ROLES[_r] = _desc


def load_5domain_coldstart_graphs(sm: SentenceTransformer, valid_roles: set) -> List[nx.DiGraph]:
    graphs: List[nx.DiGraph] = []
    base = REPO_ROOT / "results/5domain_baseline"
    for b in ("humaneval_plus", "mbpp_plus", "mmlu_pro", "aqua", "hotpotqa"):
        cs_dir = base / f"argdesigner_work_{b}_seed42/cold_start"
        pts = sorted(cs_dir.glob("*.pt"))
        items = []
        for p in pts:
            d = torch.load(p, map_location="cpu", weights_only=False)
            if hasattr(d, "is_correct") and not bool(d.is_correct):
                continue
            roles = [node["role"] for node in d.x if isinstance(node, dict) and node.get("role") in valid_roles]
            if len(roles) != len(d.x) or len(roles) < 1:
                continue
            task_str = str(getattr(d, "task", getattr(d, "y", "")))
            ei = d.edge_index.cpu().numpy().T.tolist() if hasattr(d, "edge_index") and d.edge_index.numel() > 0 else []
            items.append((task_str, roles, ei))
        if not items:
            continue
        embs = sm.encode([x[0] for x in items], batch_size=64, show_progress_bar=False)
        for (_, roles, ei), emb in zip(items, embs):
            G = nx.DiGraph()
            for idx, r in enumerate(roles):
                G.add_node(idx, role=r)
            for u, v in ei:
                if 0 <= u < len(roles) and 0 <= v < len(roles) and u != v:
                    G.add_edge(int(u), int(v))
            G.graph["final_roles"] = roles + ["END_TOKEN"]
            G.graph["task_embedding"] = torch.tensor(emb, dtype=torch.float32)
            graphs.append(G)
    return graphs


def train_or_load_ofa_5domain(sm: SentenceTransformer, out_dir: Path) -> OFAModel:
    ckpt_path = out_dir / "ofa_stage3_5domain_finetuned.pth"
    role_names = list(EXTENDED_OFA_ROLES.keys())
    role_embs_arr = sm.encode([EXTENDED_OFA_ROLES[r] for r in role_names], show_progress_bar=False)
    role_embeddings_dict = {r: torch.tensor(e, dtype=torch.float32) for r, e in zip(role_names, role_embs_arr)}

    args_ft = make_ofa_args(out_dir, epochs=40, lr=5e-4, batch_size=16)
    model = OFAModel(args_ft, role_embeddings_dict).to("cpu")
    if ckpt_path.exists():
        print(f"[EXP-66A] Loading cached 5-domain Stage-3 OFA-MAS checkpoint: {ckpt_path}", flush=True)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    pre_graphs = load_ofa_pretrain_graphs(sm, set(role_names))
    ft_graphs = load_5domain_coldstart_graphs(sm, set(role_names))
    print(f"[EXP-66A] Loaded {len(pre_graphs)} pretrain graphs + {len(ft_graphs)} 5-domain cold-start graphs.", flush=True)

    args_s1 = make_ofa_args(out_dir, epochs=25, lr=2e-3, batch_size=32)
    model = train_ofa_model(args_s1, pre_graphs, model, is_pretraining=True, unconditional=True)

    args_s2 = make_ofa_args(out_dir, epochs=30, lr=2e-3, batch_size=32)
    model = train_ofa_model(args_s2, pre_graphs, model, is_pretraining=True, unconditional=False)

    model = train_ofa_model(args_ft, ft_graphs, model, is_pretraining=False, unconditional=False)
    torch.save(model.state_dict(), ckpt_path)
    print(f"[EXP-66A] 5-domain 3-Stage OFA-MAS CPU training finished in {time.time() - t0:.1f}s (0 API)!", flush=True)
    model.eval()
    return model


def build_ofa_test_graph_for_domain(g: nx.DiGraph, task_text: str, benchmark: str) -> TestGraph:
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    domain = "humaneval" if is_code else ("hotpotqa" if benchmark == "hotpotqa" else "mmlu")
    decision_method = "FinalWriteCode" if is_code else "FinalRefer"
    if domain == "hotpotqa":
        PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQAPromptSet

    pyg = convert_to_pyg_graph(g, task_text)
    prompt_set = PromptSetRegistry.get(domain)
    tg = TestGraph.__new__(TestGraph)
    tg.domain = domain
    tg.llm_name = "qwen-flash"
    tg.decision_node = AgentRegistry.get(decision_method, **{"domain": domain, "llm_name": "qwen-flash"})
    tg.nodes = {}

    agent_type = "CodeWriting" if is_code else "AnalyzeAgent"
    for node_feat in pyg.x:
        role = node_feat["role"]
        if domain == "hotpotqa" and hasattr(prompt_set, "get_analyze_constraint"):
            base_desc = EXTENDED_OFA_ROLES.get(role, "")
            constraint = base_desc + (
                "\nUse the reference passages and any peer agents' analyses critically. "
                "Give a concise reasoning trace and end with: Final Answer: <concise exact answer>\n"
            )
        else:
            try:
                constraint = prompt_set.get_description(role)
            except Exception:
                constraint = EXTENDED_OFA_ROLES.get(role, "")

        kwargs: Dict[str, Any] = {"role": role, "domain": domain, "llm_name": "qwen-flash"}
        if not is_code:
            kwargs["constraint"] = constraint
        else:
            try:
                prompt_set.get_description(role)
            except Exception:
                kwargs["role"] = "Programming Expert"
        agent = AgentRegistry.get(agent_type, **kwargs)
        if not is_code:
            agent.constraint = constraint
        tg.add_node(agent)

    node_list = list(tg.nodes.values())
    if pyg.edge_index.numel() > 0:
        for src_idx, dst_idx in pyg.edge_index.cpu().numpy().T:
            if 0 <= src_idx < len(node_list) and 0 <= dst_idx < len(node_list) and src_idx != dst_idx:
                node_list[src_idx].add_successor(node_list[dst_idx], "spatial")
    return tg


async def eval_benchmark(benchmark: str, model: OFAModel, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    bdir = out_dir / benchmark
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = bdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-66A] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    all_records, all_ids = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    torch.manual_seed(42)
    sampled = {}
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("task_id", rec.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}")))
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), dtype=torch.float32)
        g = model.sample(task_query_embedding=emb, max_nodes=6)
        if g.number_of_nodes() == 0:
            g.add_node(0, role="Programming Expert" if benchmark == "mbpp_plus" else "Knowlegable Expert")
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled[tid] = (g, task_text, len(nodes), g.number_of_edges(), roles, len(roles) != len(set(roles)))

    ckpt_path = bdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-66A {benchmark}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("task_id", rec.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        g, task_text, n_nodes, n_edges, roles, has_dup = sampled[tid]
        tg = build_ofa_test_graph_for_domain(g, task_text, benchmark)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        acc, rew, meta = grade_record(benchmark, rec, str(raw_ans), "eval")
        row = {
            "task_id": tid,
            "acc": float(acc),
            "reward": float(rew),
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "roles": roles,
            "has_dup": has_dup,
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "solution": meta.get("EvalPlusSolution", ""),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}"))) in existing
                ]
                ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-66A {benchmark}] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"cur_rew={np.mean([x['reward'] for x in ordered]) * 100:.2f}% | "
                    f"avg_nodes={np.mean([x['num_nodes'] for x in ordered]):.2f} | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [
        existing[str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    res: Dict[str, Any] = {
        "benchmark": benchmark,
        "method": "OFA-MAS (WWW'26)",
        "total_heldout": len(ordered_all),
        "raw_acc": round(float(np.mean([x["acc"] for x in ordered_all])) * 100.0, 2),
        "reward_f1": round(float(np.mean([x["reward"] for x in ordered_all])) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "avg_edges": round(float(np.mean([x["num_edges"] for x in ordered_all])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered_all if x["has_dup"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if benchmark == "mbpp_plus":
        sol_map = {x["task_id"]: x["solution"] for x in ordered_all}
        samples_path = bdir / "mbpp_plus_samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as sf:
            for tid in all_ids:
                sf.write(json.dumps({"task_id": tid, "solution": sol_map.get(tid, "pass")}, ensure_ascii=False) + "\n")
        cmd = [sys.executable, "-m", "evalplus.evaluate", "--dataset", "mbpp", "--samples", str(samples_path)]
        subprocess.run(cmd, check=True)
        eval_res_path = bdir / "mbpp_plus_samples_eval_results.json"
        if not eval_res_path.exists():
            eval_res_path = list(bdir.glob("*eval_results.json"))[0]
        ev = json.loads(eval_res_path.read_text(encoding="utf-8"))["eval"]
        held_ids = [x["task_id"] for x in ordered_all]
        base_pass = sum(1 for t in held_ids if ev[t] and ev[t][0]["base_status"] == "pass")
        plus_pass = sum(1 for t in held_ids if ev[t] and ev[t][0]["base_status"] == "pass" and ev[t][0]["plus_status"] == "pass")
        res["base_pass"] = base_pass
        res["base_acc"] = round(base_pass / len(held_ids) * 100.0, 2)
        res["plus_pass"] = plus_pass
        res["plus_acc"] = round(plus_pass / len(held_ids) * 100.0, 2)

    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-66A DONE] {benchmark}: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp65_2026_baselines_pilot/ofamas"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    model = train_or_load_ofa_5domain(sm, out_dir)

    summary = {}
    for b in ("humaneval_plus", "mmlu_pro", "mbpp_plus", "aqua", "hotpotqa"):
        summary[b] = await eval_benchmark(b, model, sm, out_dir)
    (out_dir / "summary_5domains.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-66A OFA-MAS (WWW'26) FULL 5-DOMAIN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
