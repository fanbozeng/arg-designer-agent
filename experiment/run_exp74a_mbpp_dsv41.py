"""EXP-74A: Work-2 Cross-LLM Generalization on MBPP+ (338 held-out) with `deepseek-v4.1-flash-1017`.

Zero retraining, zero prompt changes (identical to EXP-41 assert-fixed MBPP+ evaluator):
- ours_mbpp_dsv41: results/exp36_code_plus_aligned/mbpp_plus/exp36_model.pth (no_repeat_roles=True)
- official_mbpp_dsv41: results/5domain_baseline/argdesigner_work_mbpp_plus_seed42/model/best_model.pth (no_repeat_roles=False)
- Runs official `evalplus.evaluate` for Base Pass@1 and Strict Plus Pass@1.
- Logs exact Prompt/Completion/Total tokens and API calls with automatic resume.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp23b_official_robustness import load_native_model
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

LLM_NAME = "deepseek-v4.1-flash-1017"
NUM_ROUNDS = 2
CONCURRENCY = 8


def extract_python_code(raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    return prepend_prompt_imports(rec["prompt"], code)


def load_group_model(group: str):
    if group == "official_mbpp_dsv41":
        ckpt = REPO_ROOT / "results/exp01_recheck/mbpp_plus_orig/argdesigner_work_mbpp_plus_seed42/model/best_model.pth"
        return load_native_model(ckpt), False

    cfg = get_domain_config("mbpp_plus")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    exp36_dir = REPO_ROOT / "results/exp36_code_plus_aligned/mbpp_plus"
    args_obj, data_stats = build_domain_args("mbpp_plus", exp36_dir, clean_roles_dict)
    model = make_model(args_obj, data_stats)
    model.load_state_dict(torch.load(exp36_dir / "exp36_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, True


async def run_group(group: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / group
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-74A] Skipping completed ({group})", flush=True)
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
        print(f"[EXP-74A {group}] Resuming {len(existing)}/338 samples", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    cfg = get_domain_config("mbpp_plus")
    all_records, _ = load_benchmark("mbpp_plus")
    eval_records = all_records[TRAIN_SPLIT_SIZE:]
    assert len(eval_records) == 338, f"Expected 338 held-out MBPP+ tasks, got {len(eval_records)}"

    model, no_repeat = load_group_model(group)
    torch.manual_seed(42)
    np.random.seed(42)

    # Pre-sample graphs deterministically on CPU so resume matches exact sequence
    sampled_graphs: Dict[str, Any] = {}
    for idx, rec in enumerate(eval_records):
        tid = rec["task_id"]
        task_text = format_task("mbpp_plus", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=no_repeat)[0]
        nodes = list(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, len(nodes), roles, len(roles) != len(set(roles)))

    pending = [r for r in eval_records if r["task_id"] not in existing]
    print(f"[EXP-74A {group}] Running {len(pending)} pending tasks with {LLM_NAME} (K={NUM_ROUNDS}, no_repeat={no_repeat})", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(CONCURRENCY)
    done_cnt = len(existing)
    lock = asyncio.Lock()

    async def worker(rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec["task_id"]
        g, task_text, n_nodes, roles, has_dup = sampled_graphs[tid]
        async with sem:
            try:
                pyg_data = convert_to_pyg_graph(g, task_text)
                tg = TestGraph(domain=cfg["domain"], llm_name=LLM_NAME, decision_method=cfg["decision_method"], pyg_data=pyg_data)
                raw = await asyncio.wait_for(tg.arun({"task": task_text}, NUM_ROUNDS), timeout=120)
                raw_ans = raw[0] if isinstance(raw, list) else raw
                sol = extract_python_code(str(raw_ans), rec)
            except Exception as e:
                print(f"[EXP-74A {group}] ERR on {tid}: {str(e)[:120]}", flush=True)
                sol = ""
            async with lock:
                existing[tid] = {"task_id": tid, "solution": sol}
                meta_map[tid] = {"num_nodes": n_nodes, "roles": roles, "has_dup": has_dup}
                done_cnt += 1
                if done_cnt % 15 == 0 or done_cnt == len(eval_records):
                    with samples_path.open("w", encoding="utf-8") as f:
                        for r in eval_records:
                            if r["task_id"] in existing:
                                f.write(json.dumps(existing[r["task_id"]], ensure_ascii=False) + "\n")
                    stats_path.write_text(json.dumps(meta_map, indent=2, ensure_ascii=False), encoding="utf-8")
                    c = read_counters()
                    print(f"[EXP-74A {group}] {done_cnt}/338 | tok={int(c['total_tokens']):,} | api={int(c['api_calls'])} | elapsed={time.time()-t0:.1f}s", flush=True)

    await asyncio.gather(*(worker(r) for r in pending))

    # Final flush in exact order
    with samples_path.open("w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(existing[r["task_id"]], ensure_ascii=False) + "\n")
    stats_path.write_text(json.dumps(meta_map, indent=2, ensure_ascii=False), encoding="utf-8")
    tok_stats = read_counters()

    print(f"[EXP-74A {group}] Running official evalplus.evaluate on {samples_path}...", flush=True)
    eval_res = run_evalplus_cli("mbpp", samples_path)
    eval_json = samples_path.with_name(samples_path.stem + "_padded_eval_results.json")
    if not eval_json.exists():
        cands = list(gdir.glob("*eval_results*.json"))
        eval_json = cands[0] if cands else eval_json
    ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
    held_ids = {r["task_id"] for r in eval_records}
    base_pass = sum(1 for tid in held_ids if ev_data["eval"][tid][0]["base_status"] == "pass")
    plus_pass = sum(1 for tid in held_ids if ev_data["eval"][tid][0]["plus_status"] == "pass")
    both_pass = sum(
        1 for tid in held_ids
        if ev_data["eval"][tid][0]["base_status"] == "pass" and ev_data["eval"][tid][0]["plus_status"] == "pass"
    )
    avg_nodes = float(np.mean([meta_map[r["task_id"]]["num_nodes"] for r in eval_records]))
    dup_cnt = int(sum(1 for r in eval_records if meta_map[r["task_id"]]["has_dup"]))

    summary = {
        "group": group,
        "benchmark": "mbpp_plus",
        "llm_name": LLM_NAME,
        "num_rounds": NUM_ROUNDS,
        "total_heldout": 338,
        "base_pass": base_pass,
        "base_acc": round(base_pass / 338 * 100, 2),
        "plus_pass": plus_pass,
        "plus_acc": round(plus_pass / 338 * 100, 2),
        "strict_both_pass": both_pass,
        "strict_both_acc": round(both_pass / 338 * 100, 2),
        "avg_nodes": round(avg_nodes, 2),
        "duplicate_role_tasks": dup_cnt,
        **tok_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-74A {group}] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp74a_mbpp_dsv41"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    results = {}
    for g in ("ours_mbpp_dsv41", "official_mbpp_dsv41"):
        results[g] = await run_group(g, sm, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-74A SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
