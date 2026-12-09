"""Evaluate a saved MMLU-Pro graph policy and align its per-task results to EXP-01."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.args import Args
from experiment.diagnose_mmlu_pro_v2 import diagnosis_c
from experiment.model import ARGDesigner
from experiment.run_pilot_dag_dpo_general import eval_variant, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, load_benchmark
from mas_framework.llm.gpt_chat import MINE_API_KEY, MINE_BASE_URL


async def evaluate(args: argparse.Namespace) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_args = Args().update_args()
    for key, value in checkpoint["args"].items():
        setattr(model_args, key, value)
    model_args.device = "cpu"
    model = ARGDesigner(model_args, checkpoint["data_statistics"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    dataset, _ = load_benchmark("mmlu_pro")
    eval_data = dataset[TRAIN_SPLIT_SIZE:]
    if len(eval_data) != 160:
        raise RuntimeError(f"Expected 160 held-out tasks, found {len(eval_data)}")
    sentence_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
    )

    if args.preflight_only:
        print(json.dumps({
            "checkpoint_loaded": True,
            "test_questions": len(eval_data),
            "encoder_loaded_from_local_cache": True,
            "api_base_url_configured": bool(MINE_BASE_URL.strip()),
            "api_key_configured": bool(MINE_API_KEY.strip()),
            "api_calls": 0,
        }, ensure_ascii=False, indent=2))
        return
    if not MINE_BASE_URL.strip() or not MINE_API_KEY.strip():
        raise RuntimeError("BASE_URL/OPENAI_BASE_URL and API_KEY/OPENAI_API_KEY must be configured")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_task_path = args.output_dir / "pure30_mlefix_mmlu_pro_per_task.json"
    summary_path = args.output_dir / "pure30_mlefix_mmlu_pro_summary.json"
    cfg = get_domain_config("mmlu_pro")
    result = await eval_variant(
        "mmlu_pro",
        cfg,
        "Pure-30 MLE/Warm-Start fix",
        model,
        eval_data,
        sentence_model,
        llm_name=args.llm_model,
        batch_size=args.batch_size,
        per_task_out_path=per_task_path,
    )

    exp01_path = ROOT / "results/5domain_baseline/argdesigner_mmlu_pro_seed42.json"
    diagnosis = diagnosis_c(exp01_path, per_task_path)
    report = {
        "benchmark": "mmlu_pro",
        "seed": args.seed,
        "n_eval": len(eval_data),
        "model": args.llm_model,
        "temperature": 1.0,
        "enable_thinking": False,
        "max_tokens": 1000,
        "num_rounds": cfg["num_rounds"],
        "checkpoint": str(checkpoint_path),
        "train_stats": checkpoint.get("train_stats"),
        "result": result,
        "per_task_results": str(per_task_path),
        "exp01_per_task_results": str(exp01_path),
        "diagnosis_c_vs_exp01": diagnosis,
    }
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    diagnosis_path = args.output_dir / "pure30_mlefix_vs_exp01_diagnosis_c.json"
    diagnosis_path.write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "api_calls": result["api_calls"],
        "accuracy": result["acc"],
        "solved": result["solved"],
        "total": result["total"],
        "average_nodes": result["avg_nodes"],
        "total_tokens": result["total_tokens"],
        "diagnosis_c_vs_exp01": diagnosis,
        "per_task_results": str(per_task_path),
        "summary": str(summary_path),
    }, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results/tier2_mmlu_pro_strong/v2_mlefix_original30_checkpoint.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/tier2_mmlu_pro_strong/pure30_mlefix_eval",
    )
    parser.add_argument("--llm-model", default="qwen-flash")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-only", action="store_true", help="Load local assets and exit without API calls")
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == "__main__":
    main()
