"""Reusable Multi-Domain DAG-DPO-ARG Runner (Supports Pilot & Full 5-Domain 4-Row Ablation).

Strictly matched to EXP-01 (`experiment/run_unified_5benchmarks.py`):
  - Same LLM (`qwen-flash`), T=1.0, max_tokens=1000, num_rounds=2
  - Same domain prompts, agent types, decision methods, TestGraph, and grade_record()
  - Cold-start preference pool over multi-agent candidate DAGs [Chain-2, Chain-3, Star-4]
  - Local PyTorch training of 3 new variants (Full, w/o M1 StructDec, w/o M2 Graph-DPO)
  - 4th row (w/o ALL = Official ARG-Designer) loaded directly from EXP-01 (0 extra API calls)
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import networkx as nx
import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import (
    GraphCandidate,
    build_preference_pairs,
    train_dag_dpo,
)
from experiment.utils import convert_to_pyg_graph, generate_graph, get_kwargs
from mas_framework.graph.graph import Graph, TestGraph
from mas_framework.prompt.humaneval_prompt_set import ROLE_DESCRIPTION as CODE_ROLES
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES


def get_domain_config(benchmark: str) -> Dict[str, Any]:
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    domain = "humaneval" if is_code else ("hotpotqa" if benchmark == "hotpotqa" else "mmlu")
    return {
        "is_code": is_code,
        "domain": domain,
        "arg_dataset": "humaneval" if is_code else "mmlu",
        "agent_type": "CodeWriting" if is_code else "AnalyzeAgent",
        "decision_method": "FinalWriteCode" if is_code else "FinalRefer",
        "roles_dict": CODE_ROLES if is_code else MMLU_ROLES,
        "num_rounds": 2,
    }


def get_task_id(benchmark: str, rec: Dict[str, Any], idx: int) -> str:
    return str(rec.get("task_id", rec.get("id", f"{benchmark}_{idx}")))


def pyg_to_nx_dag(flow_g: Any, role_emb_map: Dict[str, torch.Tensor], default_role: str) -> nx.DiGraph:
    G = nx.DiGraph()
    roles: List[str] = []
    if hasattr(flow_g, "x") and isinstance(flow_g.x, list):
        for item in flow_g.x:
            if isinstance(item, dict) and "role" in item:
                roles.append(str(item["role"]))
            else:
                roles.append(default_role)
    elif hasattr(flow_g, "roles") and flow_g.roles:
        roles = [str(r) for r in flow_g.roles]
    elif hasattr(flow_g, "x") and hasattr(flow_g.x, "shape"):
        roles = [default_role] * int(flow_g.x.shape[0])

    for idx, r in enumerate(roles):
        r_str = r if r in role_emb_map else default_role
        G.add_node(idx, role=r_str, role_embedding=role_emb_map[r_str].detach().cpu().numpy())

    if hasattr(flow_g, "edge_index") and flow_g.edge_index is not None and flow_g.edge_index.numel() > 0:
        ei = flow_g.edge_index.detach().cpu().numpy()
        for k in range(ei.shape[1]):
            u, v = int(ei[0, k]), int(ei[1, k])
            if 0 <= u < v < len(roles):
                G.add_edge(u, v, label=1)
    return G


async def collect_cold_start_pool(
    benchmark: str,
    cfg: Dict[str, Any],
    train_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    role_emb_map: Dict[str, torch.Tensor],
    cache_path: Path,
    llm_name: str = "qwen-flash",
    batch_size: int = 4,
) -> Dict[str, List[GraphCandidate]]:
    if cache_path.exists():
        print(f"[ColdStart {benchmark}] Reusing cached pool: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    candidate_configs = [("Chain", 2), ("Chain", 3), ("Star", 4)]
    default_role = next(iter(cfg["roles_dict"].keys()))
    cands_by_task: Dict[str, List[GraphCandidate]] = {}

    task_texts = [format_task(benchmark, rec) for rec in train_data]
    task_embs = [torch.tensor(sentence_model.encode(tt)).float() for tt in task_texts]
    task_ids = [get_task_id(benchmark, rec, i) for i, rec in enumerate(train_data)]

    reset_counters()
    t0 = time.time()
    for mode_name, agent_num in candidate_configs:
        kw = get_kwargs(mode_name, agent_num)
        base_graph = Graph(
            domain=cfg["domain"],
            llm_name=llm_name,
            agent_names=[cfg["agent_type"]] * agent_num,
            decision_method=cfg["decision_method"],
            **kw,
        )
        score_sum = 0.0
        for ib in range(math.ceil(len(train_data) / batch_size)):
            b_start = ib * batch_size
            b_end = min(len(train_data), b_start + batch_size)
            before = read_counters()
            coros, metas = [], []
            for idx in range(b_start, b_end):
                rg = copy.deepcopy(base_graph)
                flow_g = rg.to_pyg_graph({"task": task_texts[idx]})
                tg = TestGraph(
                    domain=cfg["domain"],
                    llm_name=llm_name,
                    decision_method=cfg["decision_method"],
                    pyg_data=flow_g,
                )
                coros.append(tg.arun({"task": task_texts[idx]}, cfg["num_rounds"]))
                metas.append((idx, flow_g))
            results = await asyncio.gather(*coros, return_exceptions=True)
            after = read_counters()
            batch_tok = max(1, int((after["total_tokens"] - before["total_tokens"]) / max(len(metas), 1)))

            for res, (idx, flow_g) in zip(results, metas):
                ans_text = "" if isinstance(res, Exception) else (res[0] if isinstance(res, list) and res else str(res))
                acc, rew, _ = grade_record(benchmark, train_data[idx], ans_text, "cold_start")
                # Use continuous F1 reward on hotpotqa (matches EXP-01 is_good = rew >= 0.5), exact acc elsewhere
                sc = float(rew) if benchmark == "hotpotqa" else float(acc)
                nxg = pyg_to_nx_dag(flow_g, role_emb_map, default_role)
                tid = task_ids[idx]
                cands_by_task.setdefault(tid, []).append(
                    GraphCandidate(
                        task_id=tid,
                        graph=nxg,
                        task_embedding=task_embs[idx],
                        score=sc,
                        total_tokens=batch_tok,
                    )
                )
                score_sum += sc
        print(
            f"[ColdStart {benchmark}] {mode_name}-{agent_num} done ({time.time()-t0:.1f}s) | "
            f"avg_score={score_sum/len(train_data)*100:.2f}% | cum_calls={read_counters()['api_calls']:.0f}",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cands_by_task, cache_path)
    print(f"[ColdStart {benchmark}] Saved pool -> {cache_path} | stats={read_counters()}", flush=True)
    return cands_by_task


async def eval_variant(
    benchmark: str,
    cfg: Dict[str, Any],
    name: str,
    model: ARGDesigner,
    eval_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    llm_name: str = "qwen-flash",
    batch_size: int = 4,
    per_task_out_path: Path | None = None,
) -> Dict[str, Any]:
    model.eval()
    reset_counters()
    t0 = time.time()
    ev_acc, ev_rew, ev_total = 0.0, 0.0, 0
    node_counts, edge_counts = [], []
    per_task = []

    for ib in range(math.ceil(len(eval_data) / batch_size)):
        batch = eval_data[ib * batch_size : (ib + 1) * batch_size]
        coros, metas = [], []
        for idx_in_b, rec in enumerate(batch):
            task_text = format_task(benchmark, rec)
            tid = get_task_id(benchmark, rec, TRAIN_SPLIT_SIZE + ib * batch_size + idx_in_b)
            emb = torch.tensor(sentence_model.encode(task_text), device="cpu").float()
            gen_graphs = generate_graph(model, emb, cfg["roles_dict"], tid)
            if gen_graphs and gen_graphs[0].number_of_nodes() > 0:
                g = gen_graphs[0]
                node_counts.append(g.number_of_nodes())
                edge_counts.append(g.number_of_edges())
                pyg_data = convert_to_pyg_graph(g, task_text)
                fallback = False
            else:
                fg = Graph(
                    domain=cfg["domain"],
                    llm_name=llm_name,
                    agent_names=[cfg["agent_type"]] * 2,
                    decision_method=cfg["decision_method"],
                    **get_kwargs("Chain", 2),
                )
                node_counts.append(2)
                edge_counts.append(1)
                pyg_data = fg.to_pyg_graph({"task": task_text})
                fallback = True
            tg = TestGraph(
                domain=cfg["domain"],
                llm_name=llm_name,
                decision_method=cfg["decision_method"],
                pyg_data=pyg_data,
            )
            coros.append(tg.arun({"task": task_text}, num_rounds=cfg["num_rounds"]))
            metas.append((rec, tid, node_counts[-1], edge_counts[-1], fallback, None if fallback else g))

        results = await asyncio.gather(*coros, return_exceptions=True)
        for (rec, tid, nn, ne, fb, graph), res in zip(metas, results):
            ans_text = "" if isinstance(res, Exception) else (res[0] if isinstance(res, list) and res else str(res))
            acc, rew, detail = grade_record(benchmark, rec, ans_text, "eval")
            ev_acc += acc
            ev_rew += rew
            ev_total += 1
            per_task.append({
                **detail,
                "task_id": tid,
                "acc": acc,
                "reward": rew,
                "nodes": nn,
                "edges": ne,
                "roles": list(graph.graph.get("roles", [])) if graph is not None else [],
                "fallback": fb,
                "third_node_decision": graph.graph.get("third_node_decision") if graph is not None else None,
            })
        if per_task_out_path is not None:
            per_task_out_path.parent.mkdir(parents=True, exist_ok=True)
            per_task_out_path.write_text(
                json.dumps(per_task, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    c = read_counters()
    out = {
        "variant": name,
        "acc": ev_acc / max(ev_total, 1),
        "reward": ev_rew / max(ev_total, 1),
        "solved": ev_acc,
        "total": ev_total,
        "avg_nodes": float(np.mean(node_counts)) if node_counts else 0.0,
        "avg_edges": float(np.mean(edge_counts)) if edge_counts else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        **c,
    }
    if per_task_out_path is not None:
        out["per_task_results_path"] = str(per_task_out_path)
    print(
        f"[Eval {benchmark} | {name}] Acc/EM={out['acc']*100:.2f}% | Rew/F1={out['reward']*100:.2f}% | "
        f"Nodes={out['avg_nodes']:.2f}, Edges={out['avg_edges']:.2f} | "
        f"Tok={out['total_tokens']/1e3:.1f}K, Calls={out['api_calls']:.0f} ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=["hotpotqa", "mmlu_pro", "aqua", "humaneval_plus", "mbpp_plus"])
    parser.add_argument("--n_train", type=int, default=30)
    parser.add_argument("--n_eval", type=int, default=60)
    parser.add_argument("--min_nodes", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_tag", default="pilot")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = get_domain_config(args.benchmark)
    work_dir = REPO_ROOT / f"results/pilot_dag_dpo_{args.benchmark}"
    work_dir.mkdir(parents=True, exist_ok=True)

    dataset, _ = load_benchmark(args.benchmark)
    train_data = dataset[: args.n_train]
    eval_data = dataset[TRAIN_SPLIT_SIZE : TRAIN_SPLIT_SIZE + args.n_eval]
    eval_ids = [get_task_id(args.benchmark, r, TRAIN_SPLIT_SIZE + i) for i, r in enumerate(eval_data)]

    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    roles_dict = cfg["roles_dict"]
    role_names = list(roles_dict.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    role_emb_map = {
        r: torch.tensor(sentence_model.encode(f"{r}: {roles_dict[r]}")).float() for r in role_names
    }
    with open(work_dir / "precomputed_role_embeddings.pkl", "wb") as f:
        pickle.dump(role_emb_map, f)

    cands_by_task = await collect_cold_start_pool(
        args.benchmark, cfg, train_data, sentence_model, role_emb_map, work_dir / "cold_start_pool.pt"
    )
    if args.min_nodes > 1:
        cands_by_task = {
            tid: [c for c in cs if c.graph.number_of_nodes() >= args.min_nodes]
            for tid, cs in cands_by_task.items()
        }
    pos_cands, pref_pairs, c_ref = build_preference_pairs(
        cands_by_task, lam=args.lam, min_margin=0.015, max_pairs_per_task=6
    )
    n_corr = sum(1 for p in pref_pairs if p.pair_type == "correctness")
    n_pars = sum(1 for p in pref_pairs if p.pair_type == "parsimony")
    print(
        f"[Pairs {args.benchmark}] PosGraphs={len(pos_cands)}, PrefPairs={len(pref_pairs)} "
        f"(correctness={n_corr}, parsimony={n_pars}), c_ref={c_ref:.1f}",
        flush=True,
    )

    def build_model(use_struct_dec: bool) -> ARGDesigner:
        a = Args().update_args()
        a.device = "cpu"
        a.dataset = cfg["arg_dataset"]
        a.dataset_name = cfg["arg_dataset"]
        a.data_dir = str(work_dir)
        a.role_mapping = role_to_id
        a.id_to_role = id_to_role
        a.START_TOKEN_ID = len(role_to_id)
        a.END_TOKEN_ID = len(role_to_id) + 1
        a.is_dag = True
        a.max_prev_node = 4
        a.max_head_and_tail = None
        a.use_struct_dec = use_struct_dec
        a.struct_d_model = 64
        stats = {
            "max_num_nodes": 5,
            "min_num_nodes": args.min_nodes,
            "num_node_labels": len(role_to_id) + 2,
            "num_edge_labels": 1,
            "agent_nums": 4,
        }
        return ARGDesigner(a, stats)

    ablation_specs = [
        ("Full (M1+M2: StructDec + Graph-DPO)", True, True),
        ("w/o M1 (1D GRU + Graph-DPO)", False, True),
        ("w/o M2 (StructDec + Pos-Only MLE)", True, False),
    ]
    eval_results: List[Dict[str, Any]] = []

    for vname, use_m1, use_m2 in ablation_specs:
        print(f"\n=== Training {args.benchmark} | {vname} ===", flush=True)
        model = build_model(use_struct_dec=use_m1)
        tr_stats = train_dag_dpo(
            model,
            pos_cands,
            pref_pairs,
            use_graph_dpo=use_m2,
            sft_epochs=30,
            dpo_epochs=15,
            lr_sft=1e-3,
            lr_dpo=1e-4,
            beta=0.15,
            alpha_dpo=1.0,
            batch_size=8,
            seed=args.seed,
            verbose=True,
        )
        print(f"  [TrainStats] {tr_stats}", flush=True)
        variant_slug = (
            vname.lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace(":", "")
            .replace("+", "plus")
            .replace("(", "")
            .replace(")", "")
        )
        per_task_path = work_dir / (
            f"{args.out_tag}_per_task_min{args.min_nodes}_seed{args.seed}_{variant_slug}.json"
        )
        ev_out = await eval_variant(
            args.benchmark,
            cfg,
            vname,
            model,
            eval_data,
            sentence_model,
            per_task_out_path=per_task_path,
        )
        ev_out["train_stats"] = tr_stats
        eval_results.append(ev_out)

    # Row 4: Official ARG-Designer from EXP-01 on exact same eval_ids (0 API calls)
    exp01_path = REPO_ROOT / f"results/5domain_baseline/argdesigner_{args.benchmark}_seed42.json"
    exp01_raw = json.loads(exp01_path.read_text(encoding="utf-8"))
    exp01_recs = {str(r.get("TaskId", r.get("id", ""))): r for r in exp01_raw}
    exp01_sub = [exp01_recs[tid] for tid in eval_ids if tid in exp01_recs]
    if not exp01_sub:
        exp01_sub = exp01_raw[: len(eval_data)]
    exp01_sum = json.loads((REPO_ROOT / f"results/5domain_baseline/argdesigner_{args.benchmark}_seed42_summary.json").read_text(encoding="utf-8"))
    avg_tok_exp01 = exp01_sum["eval"]["total_tokens"] / max(exp01_sum["eval"]["total"], 1)

    row4 = {
        "variant": "w/o ALL (Official ARG-Designer, EXP-01)",
        "acc": float(np.mean([float(r.get("EM", r.get("Accuracy", r.get("Solved", 0.0)))) for r in exp01_sub])),
        "reward": float(np.mean([float(r.get("F1", r.get("Reward", r.get("Accuracy", r.get("Solved", 0.0))))) for r in exp01_sub])),
        "solved": float(sum(float(r.get("EM", r.get("Accuracy", r.get("Solved", 0.0)))) for r in exp01_sub)),
        "total": len(exp01_sub),
        "avg_nodes": float(np.mean([float(r["Nodes"]) for r in exp01_sub])),
        "avg_edges": float(np.mean([float(r["Edges"]) for r in exp01_sub])),
        "total_tokens": avg_tok_exp01 * len(exp01_sub),
        "api_calls": 0.0,
    }
    eval_results.append(row4)

    summary = {
        "benchmark": args.benchmark,
        "min_nodes": args.min_nodes,
        "n_train": len(train_data),
        "n_eval": len(eval_data),
        "results": eval_results,
    }
    out_path = work_dir / f"{args.out_tag}_summary_min{args.min_nodes}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n================ {args.benchmark.upper()} 4-ROW ABLATION SUMMARY ================", flush=True)
    for r in eval_results:
        print(
            f"{r['variant']:42s} | Acc/EM={r['acc']*100:5.2f}% | Rew/F1={r['reward']*100:5.2f}% | "
            f"Nodes={r['avg_nodes']:.2f} | Edges={r['avg_edges']:.2f} | Tok={r['total_tokens']/1e3:6.1f}K",
            flush=True,
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
