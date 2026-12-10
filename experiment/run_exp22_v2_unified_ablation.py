"""EXP-22: Unified 5-domain strict control-variable ablation for DAG-DPO-ARG v2 (EXP-18).

All variants share the exact EXP-18 unified hparams:
  sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15,
  lam_pop=0.05, node_loss_alpha=0.5, no_repeat_roles=True, seed=42.
Supports checkpointing per (benchmark, variant) so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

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

from experiment.run_exp18_domain_pilot import build_domain_args, eval_domain_heldout, make_model
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo

ALL_BENCHMARKS = ["humaneval_plus", "mbpp_plus", "hotpotqa", "aqua", "mmlu_pro"]
DEFAULT_VARIANTS = ["wo_m1", "wo_m2", "wo_enriched_pool"]


async def run_one(
    benchmark: str,
    variant: str,
    sentence_model: SentenceTransformer,
    out_dir: Path,
) -> Dict[str, Any]:
    per_task_path = out_dir / f"{benchmark}_{variant}_per_task.json"
    meta_path = out_dir / f"{benchmark}_{variant}_summary.json"
    if meta_path.exists():
        print(f"[EXP-22] Skipping cached ({benchmark}, {variant})")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    data_dir = REPO_ROOT / f"results/pilot_dag_dpo_{benchmark}"

    if variant == "wo_enriched_pool":
        pool_path = data_dir / "cold_start_pool.pt"
    else:
        pool_path = REPO_ROOT / f"results/exp18_{benchmark}/enriched_pool.pt"

    pool = torch.load(pool_path, map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)

    args_obj, data_stats = build_domain_args(benchmark, data_dir, cfg["roles_dict"])
    if variant == "wo_m1":
        args_obj.use_struct_dec = False

    dpo_epochs = 0 if variant == "wo_m2" else 15

    print(f"[EXP-22] Running ({benchmark}, {variant}) | pool={pool_path.name} | use_struct_dec={args_obj.use_struct_dec} | dpo_epochs={dpo_epochs}")
    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        sft_epochs=25,
        dpo_epochs=dpo_epochs,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    res = await eval_domain_heldout(benchmark, cfg, model, eval_data, sentence_model, per_task_path)
    res_full = {"benchmark": benchmark, "variant": variant, **res}
    meta_path.write_text(json.dumps(res_full, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-22] Done ({benchmark}, {variant}): acc={res['accuracy']:.2f}%, f1={res['reward_f1']:.2f}%, avg_nodes={res['avg_nodes']:.2f}, dups={res['duplicate_role_tasks']}")
    return res_full


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS)
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/exp22_ablation")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    all_results: List[Dict[str, Any]] = []
    for variant in args.variants:
        for b in args.benchmarks:
            res = await run_one(b, variant, sentence_model, out_dir)
            all_results.append(res)
            (out_dir / "summary.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-22] ALL REQUESTED ABLATIONS COMPLETE.")


if __name__ == "__main__":
    asyncio.run(main())
