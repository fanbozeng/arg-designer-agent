"""EXP-62B: Symmetric Recheck (seed=43) of MMLU-Pro T=0.2 TRUE Adversarial Attack (160 Held-Out).

Re-runs BOTH `DAG-DPO-ARG v2` (Ours) and `Official ARG-Designer` Attack under exact 61A T=0.2 protocol
with independent adversarial placement seed=43 to measure attack stability & position variance.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "0.2"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["LLM_TEMPERATURE"] = "0.2"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.run_exp46_true_robustness import (
    inject_real_faulty_agent,
    load_model_for,
    preflight_verify_injection,
)
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


async def run_attack_seed(
    method: str,
    model: Any,
    no_repeat: bool,
    sm: SentenceTransformer,
    out_dir: Path,
    seed: int = 43,
) -> Dict[str, Any]:
    tag = f"{method}_attack_seed{seed}"
    cdir = out_dir / tag
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-62B] Skipping completed ({tag})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = get_domain_config("mmlu_pro")
    all_records, _ = load_benchmark("mmlu_pro")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    rng = random.Random(seed)
    sampled: Dict[str, Tuple[Any, str, int, int, int, bool]] = {}
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        task_text = format_task("mmlu_pro", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=no_repeat)[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        target_idx = rng.randrange(len(nodes)) if nodes else 0
        sampled[tid] = (g, task_text, len(nodes), g.number_of_edges(), target_idx, len(roles) != len(set(roles)))

    ckpt_path = cdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-62B {tag}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        g, task_text, n_nodes, n_edges, target_idx, has_dup = sampled[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain=cfg["domain"],
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        inject_real_faulty_agent(tg, "mmlu_pro", target_idx)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        acc, _, meta = grade_record("mmlu_pro", rec, str(raw_ans), "eval")
        row = {
            "task_id": tid,
            "acc": float(acc),
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "target_idx": target_idx,
            "has_dup": has_dup,
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}")))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}"))) in existing
                ]
                ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-62B {tag}] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [
        existing[str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")
    hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
    res = {
        "benchmark": "mmlu_pro",
        "method": method,
        "mode": f"attack_seed{seed}",
        "temperature": 0.2,
        "attack_seed": seed,
        "total_heldout": len(ordered_all),
        "hits": hits,
        "acc": round(hits / len(ordered_all) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered_all if x["has_dup"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-62B DONE] {tag}: acc={res['acc']:.2f}%, nodes={res['avg_nodes']}, tok={int(res['total_tokens']):,}", flush=True)
    return res


async def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 43
    only = sys.argv[2] if len(sys.argv) > 2 else "both"
    methods = ("ours",) if only == "ours" else (("official",) if only == "official" else ("ours", "official"))
    print(f"[EXP-62B] MMLU-Pro T={os.environ['LLM_TEMPERATURE']} Attack Recheck (seed={seed}, methods={methods})", flush=True)
    await preflight_verify_injection()
    out_dir = REPO_ROOT / "results/exp62b_mmlu_t02_recheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    models = {m: load_model_for("mmlu_pro", m) for m in methods}
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for m in methods:
        model, no_rep = models[m]
        key = m if seed == 43 else f"{m}_seed{seed}"
        summary[key] = await run_attack_seed(m, model, no_rep, sm, out_dir, seed=seed)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== EXP-62B SUMMARY (MMLU-Pro T=0.2 Attack seed={seed}) ===", flush=True)
    for m in methods:
        key = m if seed == 43 else f"{m}_seed{seed}"
        r = summary[key]
        print(f"  {key:15s}: Attack(s{seed})={r['acc']:.2f}% ({r['hits']}/160) | nodes={r['avg_nodes']} | dup={r['duplicate_role_tasks']}/160 | tok={r['total_tokens']/1e6:.2f}M", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
