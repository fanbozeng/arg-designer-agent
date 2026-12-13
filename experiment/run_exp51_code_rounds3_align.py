"""EXP-51: Strictly align code benchmarks (HumanEval+ 124 & MBPP+ 338) to num_rounds=3.

0 training API calls:
- Directly loads frozen EXP-36 checkpoints (`results/exp36_code_plus_aligned/{humaneval_plus,mbpp_plus}/exp36_model.pth`).
- Evaluates with `num_rounds=3` (100% matching G-Designer / Work-1 code benchmark protocol),
  fixed `assert` + `>>>` internal test short-circuiting, exact zero-race Token/API counters,
  and official `evalplus.evaluate` Base & Strict Plus Pass@1.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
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

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    load_benchmark,
    prepend_prompt_imports,
    read_counters,
    reset_counters,
)


def extract_python_code(raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    return prepend_prompt_imports(rec["prompt"], code)


async def run_benchmark_r3(benchmark: str, ep_dataset: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    bdir = out_dir / benchmark
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = bdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-51] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    samples_path = bdir / f"{benchmark}_r3_samples.jsonl"
    stats_path = bdir / "meta_per_task.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-51 {benchmark}] Resuming {len(existing)} samples", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    cfg = get_domain_config(benchmark)
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    exp36_dir = REPO_ROOT / "results/exp36_code_plus_aligned" / benchmark
    args_obj, data_stats = build_domain_args(benchmark, exp36_dir, clean_roles_dict)
    model = make_model(args_obj, data_stats)
    model.load_state_dict(torch.load(exp36_dir / "exp36_model.pth", map_location="cpu", weights_only=True))
    model.eval()

    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    sampled_graphs: Dict[str, Any] = {}
    for rec in eval_data:
        tid = rec["task_id"]
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=True,
        )[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, len(nodes), len(roles) != len(set(roles)))

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def gen_one(rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec["task_id"]
        g, task_text, n_nodes, has_dup = sampled_graphs[tid]
        if tid in existing:
            if tid not in meta_map:
                meta_map[tid] = {"num_nodes": n_nodes, "has_dup": has_dup}
            return

        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 3), timeout=150)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        sol = extract_python_code(str(raw_ans), rec)
        async with lock:
            existing[tid] = {"task_id": tid, "solution": sol}
            meta_map[tid] = {"num_nodes": n_nodes, "has_dup": has_dup}
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                ordered = [existing[r["task_id"]] for r in eval_data if r["task_id"] in existing]
                samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
                stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-51 {benchmark} r=3] Done: {done_cnt}/{len(eval_data)} | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[gen_one(r) for r in eval_data])
    counters = read_counters()
    ordered_all = [existing[r["task_id"]] for r in eval_data]
    samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")

    ep_res = run_evalplus_cli(ep_dataset, samples_path)
    avg_nodes = round(float(np.mean([meta_map[r["task_id"]]["num_nodes"] for r in eval_data])), 2)
    dup_tasks = sum(1 for r in eval_data if meta_map[r["task_id"]]["has_dup"])
    res = {
        "benchmark": benchmark,
        "num_rounds": 3,
        **ep_res,
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-51 {benchmark} r=3] FINAL STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp51_code_rounds3_align"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for benchmark, ep_ds in (("humaneval_plus", "humaneval"), ("mbpp_plus", "mbpp")):
        summary[benchmark] = await run_benchmark_r3(benchmark, ep_ds, sm, out_dir)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-51] BOTH CODE ROUNDS=3 ALIGNMENT EVALUATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
