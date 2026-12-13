"""EXP-53: Measure 100% exact, zero-race held-out Token & API counts on MMLU-Pro (160), HotpotQA (160), and AQuA-RAT (214).

0 training API calls:
- MMLU-Pro (160): replays the exact 160 sampled role topologies from `results/exp18_mmlu_pro/mmlu_pro_exp18_per_task.json`.
- HotpotQA (160): replays the exact 160 sampled role topologies from `results/exp28_from_scratch/hotpotqa/hotpotqa_per_task.json`.
- AQuA-RAT (214): loads frozen `results/exp38_aqua_clean_roles/exp38_model.pth` (`no_repeat_roles=True`, `seed=42`).
- Runs each benchmark sequentially with `reset_counters()` -> `read_counters()` so prompt_tokens, completion_tokens,
  total_tokens, and api_calls are 100% exact per domain.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
CLEAN_AQUA_ROLES = ["Mathematician", "Programmer", "Economist", "Knowlegable Expert", "Critic"]
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    grade_record,
    format_task,
    load_benchmark,
    read_counters,
    reset_counters,
)


def build_chain_from_roles(roles: List[str], roles_dict: Dict[str, str], role_embs: Dict[str, torch.Tensor]) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles):
        g.add_node(i, role=r, description=roles_dict.get(r, r), role_embedding=role_embs[r])
        if i > 0:
            g.add_edge(i - 1, i)
    return g


async def eval_domain_exact(
    benchmark: str,
    graphs_by_tid: Dict[str, nx.DiGraph],
    out_dir: Path,
) -> Dict[str, Any]:
    bdir = out_dir / benchmark
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = bdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-53] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_pairs = [(f"{benchmark}_{i}", r) for i, r in enumerate(all_records) if i >= TRAIN_SPLIT_SIZE]

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    results: Dict[str, Dict[str, Any]] = {}
    done_cnt = 0

    async def run_one(tid: str, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        g = graphs_by_tid[tid]
        task_text = format_task(benchmark, rec)
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain=cfg["domain"],
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        acc, reward, _ = grade_record(benchmark, rec, str(raw_ans), "eval")
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        async with lock:
            results[tid] = {
                "task_id": tid,
                "acc": float(acc),
                "reward": float(reward),
                "num_nodes": len(nodes),
                "roles": roles,
                "has_dup": len(roles) != len(set(roles)),
            }
            done_cnt += 1
            if done_cnt % 40 == 0 or done_cnt == len(eval_pairs):
                c_now = read_counters()
                cur_acc = np.mean([x["acc"] for x in results.values()]) * 100.0
                cur_rew = np.mean([x["reward"] for x in results.values()]) * 100.0
                print(
                    f"[EXP-53 {benchmark}] Done: {done_cnt}/{len(eval_pairs)} | "
                    f"acc={cur_acc:.2f}% | f1={cur_rew:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[run_one(tid, r) for tid, r in eval_pairs])
    counters = read_counters()
    ordered = [results[tid] for tid, _ in eval_pairs]
    (bdir / "per_task.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "benchmark": benchmark,
        "num_rounds": cfg["num_rounds"],
        "total_heldout": len(ordered),
        "accuracy": round(float(np.mean([x["acc"] for x in ordered]) * 100.0), 2),
        "reward_f1": round(float(np.mean([x["reward"] for x in ordered]) * 100.0), 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered if x["has_dup"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-53 {benchmark}] FINAL EXACT:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp53_exact_tokens_3domains"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # 1. MMLU-Pro (exact EXP-18 sampled roles)
    cfg_mm = get_domain_config("mmlu_pro")
    mm_role_embs = {r: torch.tensor(sm.encode(f"{r}: {desc}")).float() for r, desc in cfg_mm["roles_dict"].items()}
    mm_tasks = json.loads((REPO_ROOT / "results/exp18_mmlu_pro/mmlu_pro_exp18_per_task.json").read_text(encoding="utf-8"))
    mm_graphs = {x["task_id"]: build_chain_from_roles(x["roles"], cfg_mm["roles_dict"], mm_role_embs) for x in mm_tasks}
    summary["mmlu_pro"] = await eval_domain_exact("mmlu_pro", mm_graphs, out_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. HotpotQA (exact EXP-28 sampled roles)
    cfg_hp = get_domain_config("hotpotqa")
    hp_role_embs = {r: torch.tensor(sm.encode(f"{r}: {desc}")).float() for r, desc in cfg_hp["roles_dict"].items()}
    hp_tasks = json.loads((REPO_ROOT / "results/exp28_from_scratch/hotpotqa/hotpotqa_per_task.json").read_text(encoding="utf-8"))
    hp_graphs = {x["task_id"]: build_chain_from_roles(x["roles"], cfg_hp["roles_dict"], hp_role_embs) for x in hp_tasks}
    summary["hotpotqa"] = await eval_domain_exact("hotpotqa", hp_graphs, out_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. AQuA-RAT (exact EXP-38 frozen model)
    cfg_aq = get_domain_config("aqua")
    clean_aq_dict = {r: cfg_aq["roles_dict"][r] for r in CLEAN_AQUA_ROLES}
    exp38_dir = REPO_ROOT / "results/exp38_aqua_clean_roles"
    args_aq, stats_aq = build_domain_args("aqua", exp38_dir, clean_aq_dict)
    model_aq = make_model(args_aq, stats_aq)
    model_aq.load_state_dict(torch.load(exp38_dir / "exp38_model.pth", map_location="cpu", weights_only=True))
    model_aq.eval()
    aq_records, _ = load_benchmark("aqua")
    aq_graphs = {}
    for i, rec in enumerate(aq_records):
        if i < TRAIN_SPLIT_SIZE:
            continue
        tid = f"aqua_{i}"
        emb = torch.tensor(sm.encode(format_task("aqua", rec)), device="cpu").float()
        aq_graphs[tid] = model_aq.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
    summary["aqua"] = await eval_domain_exact("aqua", aq_graphs, out_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-53] ALL 3 NON-CODE DOMAINS EXACT TOKEN MEASUREMENT COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
