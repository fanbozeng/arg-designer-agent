"""EXP-24: (1) Inference-time w/o Dedup ablation on MBPP+ & MMLU-Pro;
(2) Cross-LLM generalization validation on HumanEval+ using qwen-plus.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

from experiment.run_exp18_domain_pilot import build_domain_args, make_model, score_domain_graph
from experiment.run_exp23b_official_robustness import load_native_model
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


async def eval_heldout_custom(
    tag: str,
    benchmark: str,
    cfg: Dict[str, Any],
    model: Any,
    eval_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    no_repeat_roles: bool,
    llm_name: str,
    out_json: Path,
) -> Dict[str, Any]:
    model.eval()
    sem = asyncio.Semaphore(6)
    done_cnt = 0
    correct_cnt = 0

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt, correct_cnt
        task_text = format_task(benchmark, rec)
        tid = rec.get("task_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")
        emb = torch.tensor(sentence_model.encode(task_text), device="cpu").float()
        gs = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=no_repeat_roles)
        g = gs[0]
        roles = [g.nodes[n]["role"] for n in sorted(g.nodes())]
        async with sem:
            acc, rew, tok = await score_domain_graph(benchmark, cfg, rec, g, llm_name=llm_name)
        done_cnt += 1
        correct_cnt += int(acc >= 0.5)
        if done_cnt % 20 == 0 or done_cnt == len(eval_data):
            print(f"[EXP-24 {tag}] Progress: {done_cnt}/{len(eval_data)} | cur_acc={correct_cnt/done_cnt*100:.2f}% ({correct_cnt}/{done_cnt})", flush=True)
        return {
            "task_id": tid,
            "acc": acc,
            "reward": rew,
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
            "tokens": tok,
        }

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    acc_mean = float(np.mean([r["acc"] for r in results])) * 100.0
    avg_nodes = float(np.mean([r["num_nodes"] for r in results]))
    dup_cnt = sum(1 for r in results if r["has_duplicate_roles"])
    tot_tok = sum(r["tokens"] for r in results)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "tag": tag,
        "benchmark": benchmark,
        "llm_name": llm_name,
        "no_repeat_roles": no_repeat_roles,
        "accuracy": acc_mean,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_cnt,
        "total_tokens": tot_tok,
    }


def train_exp18_model(benchmark: str) -> Any:
    cfg = get_domain_config(benchmark)
    data_dir = REPO_ROOT / f"results/pilot_dag_dpo_{benchmark}"
    pool = torch.load(REPO_ROOT / f"results/exp18_{benchmark}/enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)
    args_obj, data_stats = build_domain_args(benchmark, data_dir, cfg["roles_dict"])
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
    return model


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-llm", default="qwen-plus")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/exp24_extras")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    summaries: List[Dict[str, Any]] = []

    # Part 1: w/o Dedup on MBPP+ & MMLU-Pro
    for b in ("mbpp_plus", "mmlu_pro"):
        meta_p = out_dir / f"{b}_wo_dedup_summary.json"
        if meta_p.exists():
            summaries.append(json.loads(meta_p.read_text(encoding="utf-8")))
            continue
        cfg = get_domain_config(b)
        all_records, _ = load_benchmark(b)
        eval_data = all_records[TRAIN_SPLIT_SIZE:]
        m = train_exp18_model(b)
        res = await eval_heldout_custom(
            f"{b}_wo_dedup", b, cfg, m, eval_data, sm, False, "qwen-flash", out_dir / f"{b}_wo_dedup_per_task.json"
        )
        meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append(res)

    # Part 2: Cross-LLM on HumanEval+ (Official Native vs EXP-18)
    he_cfg = get_domain_config("humaneval_plus")
    he_records, _ = load_benchmark("humaneval_plus")
    he_eval = he_records[TRAIN_SPLIT_SIZE:]

    off_meta = out_dir / f"humaneval_plus_official_{args.cross_llm}_summary.json"
    if off_meta.exists():
        summaries.append(json.loads(off_meta.read_text(encoding="utf-8")))
    else:
        off_ckpt = REPO_ROOT / "results/exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/model/best_model.pth"
        off_m = load_native_model(off_ckpt)
        res_off = await eval_heldout_custom(
            f"he_official_{args.cross_llm}", "humaneval_plus", he_cfg, off_m, he_eval, sm, False, args.cross_llm,
            out_dir / f"humaneval_plus_official_{args.cross_llm}_per_task.json",
        )
        off_meta.write_text(json.dumps(res_off, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append(res_off)

    exp18_meta = out_dir / f"humaneval_plus_exp18_{args.cross_llm}_summary.json"
    if exp18_meta.exists():
        summaries.append(json.loads(exp18_meta.read_text(encoding="utf-8")))
    else:
        exp18_m = train_exp18_model("humaneval_plus")
        res_18 = await eval_heldout_custom(
            f"he_exp18_{args.cross_llm}", "humaneval_plus", he_cfg, exp18_m, he_eval, sm, True, args.cross_llm,
            out_dir / f"humaneval_plus_exp18_{args.cross_llm}_per_task.json",
        )
        exp18_meta.write_text(json.dumps(res_18, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append(res_18)

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-24] ALL EXTRA EXPERIMENTS COMPLETE.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
