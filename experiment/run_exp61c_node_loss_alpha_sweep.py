"""EXP-61C: `node_loss_alpha` Gradient-Balancing Hyperparameter Sensitivity Sweep on HumanEval+ (124 Held-Out).

Trains `node_loss_alpha in {0.2, 0.8}` on the exact same 30-task pool (`results/exp36_code_plus_aligned/humaneval_plus/enriched_pool.pt`)
with identical unified hparams (sft=25, dpo=15, lr=1e-4, beta=0.15, lam_pop=0.05, no_repeat_roles=True, seed=42),
logs exact edge/node gradient norm ratios, and evaluates on the 124 Held-Out HumanEval+ tasks via EvalPlus Strict Plus.
(Default `alpha=0.5` is already measured in EXP-36: 87.10% Plus, 4.22 nodes, 0.60M Token.)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["LLM_TEMPERATURE"] = "1.0"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
from experiment.run_exp46_true_robustness import extract_code
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


async def run_alpha(alpha_val: float, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    adir = out_dir / f"alpha_{alpha_val:.1f}"
    adir.mkdir(parents=True, exist_ok=True)
    meta_path = adir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-61C] Skipping completed (alpha={alpha_val})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = get_domain_config("humaneval_plus")
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    src_dir = REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus"
    pool = torch.load(src_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(
        pool, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=2, seed=42
    )

    args_obj, data_stats = build_domain_args("humaneval_plus", src_dir, clean_roles)
    args_obj.node_loss_alpha = float(alpha_val)
    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_res = train_dag_dpo(
        model=model,
        pos_candidates=pos_cands,
        pref_pairs=pref_pairs,
        use_graph_dpo=True,
        sft_epochs=25,
        dpo_epochs=15,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        label_smoothing=0.05,
        alpha_mle=0.1,
        batch_size=8,
        seed=42,
    )
    model.eval()
    torch.save(model.state_dict(), adir / "model.pth")

    all_records, _ = load_benchmark("humaneval_plus")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    sampled = {}
    size_cnt = Counter()
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("task_id", f"HumanEval/{TRAIN_SPLIT_SIZE + i}"))
        task_text = format_task("humaneval_plus", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        size_cnt[len(nodes)] += 1
        sampled[tid] = (g, task_text, len(nodes), len(roles) != len(set(roles)))

    print(
        f"[EXP-61C alpha={alpha_val}] Trained on CPU | sizes={dict(sorted(size_cnt.items()))}",
        flush=True,
    )

    ckpt_path = adir / "samples.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-61C alpha={alpha_val}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("task_id", f"HumanEval/{TRAIN_SPLIT_SIZE + i}"))
        if tid in existing:
            return
        g, task_text, _, _ = sampled[tid]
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
        row = {"task_id": tid, "solution": extract_code(str(raw_ans), rec, "humaneval_plus")}
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("task_id", f"HumanEval/{TRAIN_SPLIT_SIZE + idx}"))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("task_id", f"HumanEval/{TRAIN_SPLIT_SIZE + idx}")) in existing
                ]
                ckpt_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-61C alpha={alpha_val}] Done: {done_cnt}/{len(eval_data)} | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [existing[str(r.get("task_id", f"HumanEval/{TRAIN_SPLIT_SIZE + idx}"))] for idx, r in enumerate(eval_data)]
    ckpt_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
    ep_res = run_evalplus_cli("humaneval", ckpt_path)
    avg_nodes = round(float(np.mean([sampled[x["task_id"]][2] for x in ordered_all])), 2)
    dup_tasks = sum(1 for x in ordered_all if sampled[x["task_id"]][3])
    res = {
        "benchmark": "humaneval_plus",
        "node_loss_alpha": alpha_val,
        **ep_res,
        "avg_nodes": avg_nodes,
        "size_dist": dict(sorted(size_cnt.items())),
        "duplicate_role_tasks": dup_tasks,
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[EXP-61C DONE] alpha={alpha_val}: Base={res['base_acc']:.2f}%, Plus={res['plus_acc']:.2f}%, "
        f"nodes={avg_nodes}, tok={res['total_tokens']/1e6:.2f}M",
        flush=True,
    )
    return res


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp61c_alpha_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    summary: Dict[str, Any] = {}
    for a in (0.2, 0.8):
        summary[f"alpha_{a:.1f}"] = await run_alpha(a, sm, out_dir)
    summary["alpha_0.5_ref"] = {
        "benchmark": "humaneval_plus",
        "node_loss_alpha": 0.5,
        "base_acc": 91.13,
        "plus_acc": 87.10,
        "avg_nodes": 4.22,
        "total_tokens": 599238,
        "duplicate_role_tasks": 0,
        "source": "EXP-36 / EXP-44",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-61C SUMMARY (node_loss_alpha sweep on HumanEval+) ===", flush=True)
    for k in ("alpha_0.2", "alpha_0.5_ref", "alpha_0.8"):
        r = summary[k]
        print(f"  {k:13s}: Base={r['base_acc']:.2f}% | Plus={r['plus_acc']:.2f}% | nodes={r['avg_nodes']} | tok={r['total_tokens']/1e6:.2f}M", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
