"""EXP-30: HotpotQA 160-task controlled baselines (T=1.0, max_tokens=1000, qwen-flash).

Evaluates 4 baselines strictly on the same TestGraph & grade_record("hotpotqa"):
  1. vanilla_t1: Single LLM call (T=1.0)
  2. chain_4:    4-node Chain DAG (0->1->2->3)
  3. debate_4:   4-node Full-Connected Debate DAG
  4. random_4:   4-node Random DAG (seed=42)
Supports per-method checkpointing and live progress logging every 20 tasks.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import networkx as nx
import numpy as np
import torch
from dotenv import load_dotenv
from openai import AsyncOpenAI

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from experiment.run_exp18_domain_pilot import score_domain_graph
from experiment.run_exp29_sc5_baseline import extract_short_answer
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, grade_record, load_benchmark


def build_fixed_dag(kind: str, roles: List[str], roles_dict: Dict[str, str], rng: random.Random) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles[:4]):
        g.add_node(i, role=r, description=roles_dict.get(r, ""))
    if kind == "chain_4":
        for i in range(3):
            g.add_edge(i, i + 1)
    elif kind == "debate_4":
        for i in range(4):
            for j in range(i + 1, 4):
                g.add_edge(i, j)
    elif kind == "random_4":
        for i in range(4):
            for j in range(i + 1, 4):
                if rng.random() < 0.5:
                    g.add_edge(i, j)
        if g.number_of_edges() == 0:
            g.add_edge(0, 1)
    return g


async def run_vanilla_t1(eval_data: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    meta_p = out_dir / "vanilla_t1_summary.json"
    if meta_p.exists():
        print("[EXP-30] Skipping cached vanilla_t1", flush=True)
        return json.loads(meta_p.read_text(encoding="utf-8"))

    client = AsyncOpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
    sem = asyncio.Semaphore(10)
    done = 0
    em_sum = 0.0
    f1_sum = 0.0
    lock = asyncio.Lock()

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done, em_sum, f1_sum
        prompt = format_task("hotpotqa", rec)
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
                raw = resp.choices[0].message.content or ""
            except Exception:
                raw = ""
        ans = extract_short_answer(raw)
        em, f1, _ = grade_record("hotpotqa", rec, ans, "vanilla_t1")
        async with lock:
            done += 1
            em_sum += float(em)
            f1_sum += float(f1)
            if done % 20 == 0 or done == len(eval_data):
                print(f"[EXP-30 vanilla_t1] Progress: {done}/{len(eval_data)} | EM={em_sum/done*100:.2f}% | F1={f1_sum/done*100:.2f}%", flush=True)
        return {"idx": idx, "ans": ans, "em": float(em), "f1": float(f1)}

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    (out_dir / "vanilla_t1_per_task.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "method": "vanilla_t1",
        "em": float(np.mean([r["em"] for r in results])) * 100.0,
        "f1": float(np.mean([r["f1"] for r in results])) * 100.0,
        "correct_em": int(sum(r["em"] for r in results)),
        "total": len(results),
        "avg_nodes": 1.0,
    }
    meta_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def run_fixed_topology(kind: str, cfg: Dict[str, Any], eval_data: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    meta_p = out_dir / f"{kind}_summary.json"
    if meta_p.exists():
        print(f"[EXP-30] Skipping cached {kind}", flush=True)
        return json.loads(meta_p.read_text(encoding="utf-8"))

    roles = list(cfg["roles_dict"].keys())
    rng = random.Random(42)
    sem = asyncio.Semaphore(6)
    done = 0
    em_sum = 0.0
    f1_sum = 0.0
    lock = asyncio.Lock()

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done, em_sum, f1_sum
        g = build_fixed_dag(kind, roles, cfg["roles_dict"], rng)
        async with sem:
            em, f1, tok = await score_domain_graph("hotpotqa", cfg, rec, g, llm_name="qwen-flash")
        async with lock:
            done += 1
            em_sum += float(em)
            f1_sum += float(f1)
            if done % 20 == 0 or done == len(eval_data):
                print(f"[EXP-30 {kind}] Progress: {done}/{len(eval_data)} | EM={em_sum/done*100:.2f}% | F1={f1_sum/done*100:.2f}%", flush=True)
        return {"idx": idx, "em": float(em), "f1": float(f1), "num_nodes": g.number_of_nodes(), "tokens": tok}

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    (out_dir / f"{kind}_per_task.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "method": kind,
        "em": float(np.mean([r["em"] for r in results])) * 100.0,
        "f1": float(np.mean([r["f1"] for r in results])) * 100.0,
        "correct_em": int(sum(r["em"] for r in results)),
        "total": len(results),
        "avg_nodes": 4.0,
    }
    meta_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp30_hotpotqa_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_domain_config("hotpotqa")
    all_records, _ = load_benchmark("hotpotqa")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    summaries: List[Dict[str, Any]] = []
    summaries.append(await run_vanilla_t1(eval_data, out_dir))
    for kind in ("chain_4", "debate_4", "random_4"):
        summaries.append(await run_fixed_topology(kind, cfg, eval_data, out_dir))

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-30] ALL HOTPOTQA BASELINES COMPLETE:", json.dumps(summaries, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
