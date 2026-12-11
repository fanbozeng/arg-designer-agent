"""EXP-29: Strict SC@5 (K=5 Zero-Shot CoT + pure majority vote) baseline in arg-designer-agent.

Strictly matches GDesigner's SC@5 protocol: T=1.0, ENABLE_THINKING=false, max_tokens=1000,
5 independent CoT samples per question + pure majority vote (no 6th judge LLM).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, grade_record, load_benchmark


def extract_short_answer(text: str) -> str:
    m = re.findall(r"(?:final answer|answer)\s*[:：]\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip(".")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip(".") if lines else ""


async def run_sc5_hotpotqa(out_dir: Path, k: int = 5) -> Dict[str, Any]:
    client = AsyncOpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
    all_records, _ = load_benchmark("hotpotqa")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    sem = asyncio.Semaphore(10)
    done = 0
    em_sum = 0.0
    f1_sum = 0.0
    lock = asyncio.Lock()

    async def sample_one(prompt: str) -> str:
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model="qwen-flash",
                    messages=[
                        {"role": "system", "content": "Reason step by step using the provided passages, and end with 'Final Answer: <short concise answer>'."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=1.0,
                    max_tokens=1000,
                    extra_body={"enable_thinking": False},
                )
                return resp.choices[0].message.content or ""
            except Exception:
                return ""

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done, em_sum, f1_sum
        prompt = format_task("hotpotqa", rec)
        raw_samples = await asyncio.gather(*[sample_one(prompt) for _ in range(k)])
        short_answers = [extract_short_answer(s) for s in raw_samples if s.strip()]
        if short_answers:
            norm_map: Dict[str, str] = {}
            counts = Counter()
            for ans in short_answers:
                norm = re.sub(r"\W+", " ", ans.lower()).strip()
                if norm not in norm_map:
                    norm_map[norm] = ans
                counts[norm] += 1
            voted = norm_map[counts.most_common(1)[0][0]]
        else:
            voted = ""
        em, f1, _ = grade_record("hotpotqa", rec, voted, "sc5")
        async with lock:
            done += 1
            em_sum += float(em)
            f1_sum += float(f1)
            if done % 20 == 0 or done == len(eval_data):
                print(f"[EXP-29 SC@5 hotpotqa] Progress: {done}/{len(eval_data)} | EM={em_sum/done*100:.2f}% | F1={f1_sum/done*100:.2f}%", flush=True)
        return {"idx": idx, "voted": voted, "em": float(em), "f1": float(f1)}

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hotpotqa_sc5_per_task.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "benchmark": "hotpotqa",
        "method": f"SC@{k}",
        "em": float(np.mean([r["em"] for r in results])) * 100.0,
        "f1": float(np.mean([r["f1"] for r in results])) * 100.0,
        "correct_em": int(sum(r["em"] for r in results)),
        "total": len(results),
        "api_calls": len(results) * k,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-29 SC@5] FINAL SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/exp29_sc5_baseline")
    args = parser.parse_args()
    await run_sc5_hotpotqa(args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir)


if __name__ == "__main__":
    asyncio.run(main())
