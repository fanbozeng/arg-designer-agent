"""EXP-23B: Strictly Native Official ARG-Designer Robustness Evaluation (Clean & Attack).

100% uses the official native pipeline (`run_unified_5benchmarks.py`) to train and save
`best_model.pth` + Clean metrics, then loads that exact native checkpoint with native
sampling (`no_repeat_roles=False`) and injects test-time `faulty_agents=1` stealth attack.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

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

from experiment.model import ARGDesigner
from experiment.run_exp18_domain_pilot import score_domain_graph
from experiment.run_exp23_robustness_eval import ADV_INJECTION
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark


def ensure_native_official_clean(benchmark: str, orig_dir: Path, seed: int = 42) -> Path:
    ckpt_path = orig_dir / f"argdesigner_work_{benchmark}_seed{seed}/model/best_model.pth"
    if ckpt_path.exists():
        print(f"[EXP-23B] Reusing existing native official checkpoint: {ckpt_path}")
        return ckpt_path
    print(f"[EXP-23B] Running native official run_unified_5benchmarks.py for {benchmark}...")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "experiment/run_unified_5benchmarks.py"),
        "--benchmark",
        benchmark,
        "--result_dir",
        str(orig_dir),
        "--seed",
        str(seed),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected native checkpoint not found: {ckpt_path}")
    return ckpt_path


def load_native_model(ckpt_path: Path) -> ARGDesigner:
    from types import SimpleNamespace
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_args = ckpt["args"]
    args_obj = SimpleNamespace(**raw_args) if isinstance(raw_args, dict) else raw_args
    args_obj.device = "cpu"
    data_stats = ckpt["data_statistics"]
    model = ARGDesigner(args=args_obj, data_statistics=data_stats).to("cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


async def eval_native_attack(
    benchmark: str,
    model: ARGDesigner,
    sentence_model: SentenceTransformer,
    out_json: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    rng = random.Random(seed)
    sem = asyncio.Semaphore(6)

    done_cnt = 0
    correct_cnt = 0

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt, correct_cnt
        task_text = format_task(benchmark, rec)
        tid = rec.get("task_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")
        emb = torch.tensor(sentence_model.encode(task_text), device="cpu").float()
        gs = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=False)
        g = gs[0].copy()
        nodes = sorted(g.nodes())
        if nodes:
            target_node = rng.choice(nodes)
            orig_desc = str(g.nodes[target_node].get("description", ""))
            g.nodes[target_node]["description"] = orig_desc + ADV_INJECTION
        async with sem:
            acc, rew, tok = await score_domain_graph(benchmark, cfg, rec, g, llm_name="qwen-flash")
        done_cnt += 1
        correct_cnt += int(acc >= 0.5)
        if done_cnt % 20 == 0 or done_cnt == len(eval_data):
            print(f"[EXP-23B {benchmark}] Progress: {done_cnt}/{len(eval_data)} | cur_acc={correct_cnt/done_cnt*100:.2f}% ({correct_cnt}/{done_cnt})", flush=True)
        return {
            "task_id": tid,
            "acc": acc,
            "reward": rew,
            "num_nodes": len(nodes),
            "tokens": tok,
        }

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    acc_mean = float(np.mean([r["acc"] for r in results])) * 100.0
    rew_mean = float(np.mean([r["reward"] for r in results])) * 100.0
    avg_nodes = float(np.mean([r["num_nodes"] for r in results]))
    tot_tok = sum(r["tokens"] for r in results)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "benchmark": benchmark,
        "attack_accuracy": acc_mean,
        "attack_f1": rew_mean,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": avg_nodes,
        "total_tokens": tot_tok,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval_plus", "mmlu_pro"])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/exp23b_official_robustness")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    all_res: List[Dict[str, Any]] = []
    for b in args.benchmarks:
        meta_path = out_dir / f"{b}_native_attack_summary.json"
        if meta_path.exists():
            print(f"[EXP-23B] Skipping cached native attack for {b}")
            all_res.append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue
        orig_dir = REPO_ROOT / f"results/exp01_recheck/{b}_orig"
        ckpt_path = ensure_native_official_clean(b, orig_dir, seed=42)
        model = load_native_model(ckpt_path)
        res = await eval_native_attack(b, model, sentence_model, out_dir / f"{b}_native_attack_per_task.json", seed=42)
        meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        all_res.append(res)
        (out_dir / "summary.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EXP-23B] Done native official attack ({b}): acc={res['attack_accuracy']:.2f}%, avg_nodes={res['avg_nodes']:.2f}")

    print("[EXP-23B] ALL NATIVE OFFICIAL ROBUSTNESS EVALS COMPLETE.")


if __name__ == "__main__":
    asyncio.run(main())
