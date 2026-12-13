"""EXP-42: Re-run MBPP+ (338 held-out) Robustness (2 groups) & Ablations (3 groups) under fixed `assert ` extraction.

0 training API calls:
- Robustness (faulty_agents=1):
  1. exp36_attack (EXP-36 checkpoint, no_repeat_roles=True)
  2. official_native_attack (Official Native checkpoint, no_repeat_roles=False)
- Strict Control-Variable Ablations:
  3. wo_m1 (use_struct_dec=False on EXP-36 enriched_pool.pt)
  4. wo_m2 (dpo_epochs=0 on EXP-36 enriched_pool.pt)
  5. wo_enriched_pool (cold_start_pool.pt)
Isolated in results/exp42_mbpp_fixed_ablation_robustness/, checkpointed every 20 tasks, exact group tokens/API calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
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
from experiment.run_exp23_robustness_eval import ADV_INJECTION
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_exp37_code_plus_ablation_robustness import load_or_train_group_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    load_benchmark,
    prepend_prompt_imports,
    read_counters,
    reset_counters,
)

GROUPS = ["exp36_attack", "official_native_attack", "wo_m1", "wo_m2", "wo_enriched_pool"]


def extract_python_code(raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    return prepend_prompt_imports(rec["prompt"], code)


async def run_group(group: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / group
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-42] Skipping completed ({group})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    samples_path = gdir / "mbpp_plus_samples.jsonl"
    stats_path = gdir / "meta_per_task.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-42 {group}] Resuming {len(existing)}/338", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    cfg = get_domain_config("mbpp_plus")
    all_records, _ = load_benchmark("mbpp_plus")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    model, no_repeat_roles, is_attack = load_or_train_group_model(group, "mbpp_plus")
    rng = random.Random(42)
    sampled_graphs: Dict[str, Any] = {}
    for rec in eval_data:
        tid = rec["task_id"]
        task_text = format_task("mbpp_plus", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=no_repeat_roles,
        )[0].copy()
        nodes = sorted(g.nodes())
        if is_attack and nodes:
            target_node = rng.choice(nodes)
            g.nodes[target_node]["description"] = str(g.nodes[target_node].get("description", "")) + ADV_INJECTION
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
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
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
                    f"[EXP-42 {group}] Done: {done_cnt}/{len(eval_data)} | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[gen_one(r) for r in eval_data])
    counters = read_counters()
    ordered_all = [existing[r["task_id"]] for r in eval_data]
    samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")

    ep_res = run_evalplus_cli("mbpp", samples_path)
    avg_nodes = round(float(np.mean([meta_map[r["task_id"]]["num_nodes"] for r in eval_data])), 2)
    dup_tasks = sum(1 for r in eval_data if meta_map[r["task_id"]]["has_dup"])
    res = {
        "group": group,
        "benchmark": "mbpp_plus",
        **ep_res,
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-42 {group}] STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp42_mbpp_fixed_ablation_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for group in GROUPS:
        summary[group] = await run_group(group, sm, out_dir)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-42] ALL 5 MBPP+ FIXED GROUPS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
