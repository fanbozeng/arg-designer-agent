#!/usr/bin/env python3
"""
EXP-77: TopoCov Dual-Branch Fine-Grained Ablation (w/o BiDAG-Attn vs. w/o OrthoProj)
on MMLU-Pro (160 Held-Out) and AQuA-RAT (214 Held-Out).

Strict 100% apple-to-apple match with Table 4 (exp18_mmlu_pro & exp38_aqua_clean_roles):
- 0 training API calls (pure CPU training ~15s/variant from cached enriched_pool.pt)
- Exact same hyperparameters (sft_epochs=25, dpo_epochs=15, lr=1e-4, beta=0.15, lam_pop=0.05, seed=42)
- Exact same LLM config (qwen-flash, T=1.0, max_tokens=1000, ENABLE_THINKING=false)
- Full resume support + exact Token/API tracking.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLE_DESC
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp38_aqua_clean_roles import CLEAN_MATH_ROLES
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


def train_variant(benchmark: str, ablation: str, sm: SentenceTransformer):
    cfg = get_domain_config(benchmark)
    work_dir = REPO_ROOT / "results/exp77_topocov_dual_branch" / f"work_{benchmark}"
    work_dir.mkdir(parents=True, exist_ok=True)

    if benchmark == "mmlu_pro":
        pool_path = REPO_ROOT / "results/exp18_mmlu_pro/enriched_pool.pt"
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        seen_roles = sorted(
            {
                c.graph.nodes[n]["role"]
                for cands in pool.values()
                for c in cands
                for n in c.graph.nodes()
                if c.graph.nodes[n].get("role") != "Fake"
            }
        )
        roles_dict = {r: cfg["roles_dict"].get(r, MMLU_ROLE_DESC.get(r, r)) for r in seen_roles}
        ds_tag = "mmlu"
    elif benchmark == "aqua":
        pool_path = REPO_ROOT / "results/exp38_aqua_clean_roles/enriched_pool.pt"
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_MATH_ROLES}
        ds_tag = "aqua"
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    emb_pkl = work_dir / "precomputed_role_embeddings.pkl"
    if not emb_pkl.exists():
        embs = {r: torch.tensor(sm.encode(f"{r}: {desc.strip()}")) for r, desc in roles_dict.items()}
        with open(emb_pkl, "wb") as f:
            pickle.dump(embs, f)

    pos_cands, pref_pairs, _ = build_preference_pairs(pool)
    args_obj, data_stats = build_domain_args(ds_tag, work_dir, roles_dict)
    args_obj.struct_ablation = ablation  # "wo_bidag" or "wo_ortho"

    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        sft_epochs=25,
        dpo_epochs=15,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    model.eval()
    return model, cfg


async def run_one(benchmark: str, ablation: str, sm: SentenceTransformer, out_root: Path) -> Dict[str, Any]:
    gdir = out_root / f"{benchmark}_{ablation}"
    gdir.mkdir(parents=True, exist_ok=True)
    summary_path = gdir / "summary.json"
    per_task_path = gdir / "per_task.json"
    if summary_path.exists():
        print(f"[EXP-77] Skipping already completed {benchmark} | {ablation}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"\n=== EXP-77: {benchmark} | {ablation} ===", flush=True)
    model, cfg = train_variant(benchmark, ablation, sm)

    all_records, _ = load_benchmark(benchmark)
    eval_pairs = [(f"{benchmark}_{i}", r) for i, r in enumerate(all_records) if i >= TRAIN_SPLIT_SIZE]
    n_total = len(eval_pairs)

    set_random_seed(42)
    graphs: Dict[str, Any] = {}
    for tid, rec in eval_pairs:
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=True,
        )[0]
        roles = [g.nodes[n].get("role", "") for n in sorted(g.nodes())]
        graphs[tid] = (g, task_text, roles, len(roles) != len(set(roles)))

    results: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            results[row["task_id"]] = row
        print(f"[EXP-77 {benchmark}/{ablation}] Resuming {len(results)}/{n_total}", flush=True)

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()

    async def eval_task(tid: str, rec: Dict[str, Any]) -> None:
        if tid in results:
            return
        g, task_text, roles, has_dup = graphs[tid]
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
            except Exception as e:
                print(f"[EXP-77 WARN] {benchmark}/{ablation} {tid}: {e}", flush=True)
                raw_ans = ""
        acc, _, _ = grade_record(benchmark, rec, str(raw_ans), f"exp77_{ablation}")
        async with lock:
            results[tid] = {
                "task_id": tid,
                "acc": float(acc),
                "num_nodes": len(roles),
                "roles": roles,
                "has_dup": has_dup,
            }
            if len(results) % 25 == 0 or len(results) == n_total:
                ordered = [results[t] for t, _ in eval_pairs if t in results]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c = read_counters()
                cur_acc = float(np.mean([x["acc"] for x in ordered]) * 100)
                print(
                    f"[EXP-77 {benchmark}/{ablation}] {len(results)}/{n_total} | Acc={cur_acc:.2f}% | "
                    f"avg_n={np.mean([x['num_nodes'] for x in ordered]):.2f} | tok={int(c['total_tokens']):,} | "
                    f"api={int(c['api_calls'])} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*(eval_task(t, r) for t, r in eval_pairs))
    ordered = [results[t] for t, _ in eval_pairs]
    per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    toks = read_counters()
    summary = {
        "experiment": "EXP-77 TopoCov Dual-Branch Ablation",
        "benchmark": benchmark,
        "ablation": ablation,
        "total": n_total,
        "solved": int(sum(x["acc"] for x in ordered)),
        "acc": round(float(np.mean([x["acc"] for x in ordered]) * 100), 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": int(sum(1 for x in ordered if x["has_dup"])),
        **toks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== DONE {benchmark} | {ablation} ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["mmlu_pro", "aqua", "all"], default="all")
    parser.add_argument("--ablation", choices=["wo_bidag", "wo_ortho", "all"], default="all")
    cli = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_root = REPO_ROOT / "results/exp77_topocov_dual_branch"
    out_root.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    bms = ["mmlu_pro", "aqua"] if cli.benchmark == "all" else [cli.benchmark]
    abls = ["wo_bidag", "wo_ortho"] if cli.ablation == "all" else [cli.ablation]

    for bm in bms:
        for abl in abls:
            await run_one(bm, abl, sm, out_root)


if __name__ == "__main__":
    asyncio.run(main())
