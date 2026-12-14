"""EXP-55: Strictly controlled 3 ablations (w/o M1, w/o M2, w/o Enriched Pool) on HotpotQA (EXP-54 protocol).

0 training API calls:
- Directly reuses `results/exp54_hotpotqa_clean5_em_align/enriched_pool.pt` (30 train tasks, clean 5 roles).
- All 3 variants trained on CPU (seed=42) and evaluated sequentially on the exact same 160 held-out HotpotQA tasks
  with verbatim Work-1 `spanfix` prompt (active on both workers & FinalRefer) and exact zero-race Token/API counters:
  1. `wo_m1`: `use_struct_dec=False` (1D GRU), full 6-slot pool, SFT 25 + DPO 15
  2. `wo_m2`: `use_struct_dec=True`, `use_graph_dpo=False` (SFT-only 25), full 6-slot pool
  3. `wo_enriched_pool`: `use_struct_dec=True`, 3-template subset `cs[:3]`, SFT 25 + DPO 15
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

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp48_hotpotqa_prompt_align import HotpotQASpanfixPromptSet
from experiment.run_exp54_hotpotqa_clean5_em_align import CLEAN_HOTPOT_ROLES, run_one_hotpot
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


async def run_variant(
    variant: str,
    full_pool: Dict[str, Any],
    src_dir: Path,
    out_dir: Path,
    sm: SentenceTransformer,
    eval_pairs: list,
    clean_roles_dict: Dict[str, str],
) -> Dict[str, Any]:
    vdir = out_dir / variant
    vdir.mkdir(parents=True, exist_ok=True)
    meta_path = vdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-55] Skipping completed ({variant})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    use_pool = {tid: cs[:3] for tid, cs in full_pool.items()} if variant == "wo_enriched_pool" else full_pool
    pos_cands, pref_pairs, _ = build_preference_pairs(
        use_pool, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=2, seed=42
    )
    args_obj, data_stats = build_domain_args("hotpotqa", src_dir, clean_roles_dict)
    args_obj.use_struct_dec = (variant != "wo_m1")

    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model=model,
        pos_candidates=pos_cands,
        pref_pairs=pref_pairs,
        use_graph_dpo=(variant != "wo_m2"),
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
    torch.save(model.state_dict(), vdir / "model.pth")

    sampled_graphs = {}
    size_cnt = Counter()
    combo_cnt = Counter()
    for tid, rec in eval_pairs:
        emb = torch.tensor(sm.encode(format_task("hotpotqa", rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        nodes = sorted(g.nodes())
        roles = tuple(g.nodes[n].get("role", "") for n in nodes)
        size_cnt[len(nodes)] += 1
        combo_cnt[roles] += 1
        sampled_graphs[tid] = (g, len(nodes), list(roles), len(roles) != len(set(roles)))

    print(
        f"[EXP-55 {variant}] pos={len(pos_cands)}, pairs={len(pref_pairs)} | "
        f"sizes={dict(size_cnt)} | top={combo_cnt.most_common(4)}",
        flush=True,
    )

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    results: Dict[str, Dict[str, Any]] = {}
    done_cnt = 0

    async def eval_one(tid: str, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        g, n_nodes, roles, has_dup = sampled_graphs[tid]
        res = await run_one_hotpot(rec, g, sem)
        async with lock:
            results[tid] = {
                "task_id": tid,
                "em": res["em"],
                "f1": res["f1"],
                "num_nodes": n_nodes,
                "roles": roles,
                "has_dup": has_dup,
            }
            done_cnt += 1
            if done_cnt % 40 == 0 or done_cnt == len(eval_pairs):
                c_now = read_counters()
                cur_em = np.mean([x["em"] for x in results.values()]) * 100.0
                cur_f1 = np.mean([x["f1"] for x in results.values()]) * 100.0
                print(
                    f"[EXP-55 {variant}] Done: {done_cnt}/160 | EM={cur_em:.2f}% | F1={cur_f1:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(tid, rec) for tid, rec in eval_pairs])
    counters = read_counters()
    ordered = [results[tid] for tid, _ in eval_pairs]
    (vdir / "per_task.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "benchmark": "hotpotqa",
        "variant": variant,
        "total_heldout": len(ordered),
        "solved_em": sum(1 for x in ordered if x["em"] >= 0.5),
        "accuracy_em": round(float(np.mean([x["em"] for x in ordered]) * 100.0), 2),
        "reward_f1": round(float(np.mean([x["f1"] for x in ordered]) * 100.0), 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered if x["has_dup"]),
        "size_dist": {str(k): v for k, v in sorted(size_cnt.items())},
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-55 {variant}] FINAL:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQASpanfixPromptSet

    src_dir = REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align"
    out_dir = REPO_ROOT / "results/exp55_hotpotqa_clean5_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    full_pool = torch.load(src_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    cfg = get_domain_config("hotpotqa")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_HOTPOT_ROLES}
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    all_records, _ = load_benchmark("hotpotqa")
    eval_pairs = [(f"hotpotqa_{i}", all_records[i]) for i in range(TRAIN_SPLIT_SIZE, len(all_records))]

    for variant in ("wo_m1", "wo_m2", "wo_enriched_pool"):
        summary[variant] = await run_variant(variant, full_pool, src_dir, out_dir, sm, eval_pairs, clean_roles_dict)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-55] ALL 3 HOTPOTQA CLEAN5 ABLATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
