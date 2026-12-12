"""EXP-35: Align ALL HumanEval+ (124) & MBPP+ (338) Main / Ablation / Robustness results to official EvalPlus Plus.

0 training API calls:
- Official Native Clean: 0 API (directly scores existing results/exp01_recheck/*_samples.jsonl via official EvalPlus).
- EXP-18 Full Clean: already scored in EXP-33 (results/exp33_evalplus_strict/summary.json).
- 5 test-only groups (checkpointed every 20 tasks, isolated in results/exp35_evalplus_full/):
  1. wo_m1 (1D GRU ablation)
  2. wo_m2 (SFT-only ablation)
  3. wo_enriched_pool (3-template cold-start pool ablation)
  4. exp18_attack (EXP-18 Full v2 under faulty_agents=1 stealth attack)
  5. official_native_attack (Official Native ARG-Designer under faulty_agents=1 stealth attack)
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

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp23_robustness_eval import ADV_INJECTION
from experiment.run_exp23b_official_robustness import load_native_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark, prepend_prompt_imports
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo

BENCHMARKS = [("humaneval_plus", "humaneval"), ("mbpp_plus", "mbpp")]
TEST_GROUPS = ["wo_m1", "wo_m2", "wo_enriched_pool", "exp18_attack", "official_native_attack"]


def extract_python_code(raw: str, rec: Dict[str, Any], benchmark: str) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if benchmark == "humaneval_plus" and rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
        return rec["prompt"] + "\n" + code
    return prepend_prompt_imports(rec["prompt"], code)


def build_group_model(group: str, benchmark: str):
    if group == "official_native_attack":
        ckpt = REPO_ROOT / f"results/exp01_recheck/{benchmark}_orig/argdesigner_work_{benchmark}_seed42/model/best_model.pth"
        return load_native_model(ckpt), False, True

    cfg = get_domain_config(benchmark)
    data_dir = REPO_ROOT / f"results/pilot_dag_dpo_{benchmark}"
    pool_path = (
        data_dir / "cold_start_pool.pt"
        if group == "wo_enriched_pool"
        else REPO_ROOT / f"results/exp18_{benchmark}/enriched_pool.pt"
    )
    pool = torch.load(pool_path, map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)
    args_obj, data_stats = build_domain_args(benchmark, data_dir, cfg["roles_dict"])
    if group == "wo_m1":
        args_obj.use_struct_dec = False
    dpo_epochs = 0 if group == "wo_m2" else 15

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
    model.eval()
    return model, True, (group == "exp18_attack")


async def run_group_benchmark(
    group: str,
    benchmark: str,
    ep_ds: str,
    sm: SentenceTransformer,
    out_dir: Path,
) -> Dict[str, Any]:
    gdir = out_dir / group
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / f"{benchmark}_summary.json"
    if meta_path.exists():
        print(f"[EXP-35] Skipping completed ({group}, {benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    samples_path = gdir / f"{benchmark}_samples.jsonl"
    stats_path = gdir / f"{benchmark}_meta_per_task.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-35 {group} {benchmark}] Resuming {len(existing)} samples", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = {}
    if stats_path.exists():
        meta_map = json.loads(stats_path.read_text(encoding="utf-8"))

    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    model, no_repeat_roles, is_attack = build_group_model(group, benchmark)
    rng = random.Random(42)
    # Pre-sample graphs sequentially in deterministic order so attack node choice matches EXP-23B seed=42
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
            no_repeat_roles=no_repeat_roles,
        )[0].copy()
        nodes = sorted(g.nodes())
        if is_attack and nodes:
            target_node = rng.choice(nodes)
            g.nodes[target_node]["description"] = str(g.nodes[target_node].get("description", "")) + ADV_INJECTION
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, len(nodes), len(roles) != len(set(roles)))

    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def gen_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt
        tid = rec["task_id"]
        g, task_text, n_nodes, has_dup = sampled_graphs[tid]
        if tid in existing:
            if tid not in meta_map:
                meta_map[tid] = {"num_nodes": n_nodes, "has_dup": has_dup}
            return existing[tid]

        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        sol = extract_python_code(str(raw_ans), rec, benchmark)
        row = {"task_id": tid, "solution": sol}
        async with lock:
            existing[tid] = row
            meta_map[tid] = {"num_nodes": n_nodes, "has_dup": has_dup}
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                ordered = [existing[r["task_id"]] for r in eval_data if r["task_id"] in existing]
                samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
                stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")
                avg_n = float(np.mean([v["num_nodes"] for v in meta_map.values()]))
                print(
                    f"[EXP-35 {group} {benchmark}] Done: {done_cnt}/{len(eval_data)} | "
                    f"avg_nodes={avg_n:.2f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
        return row

    await asyncio.gather(*[gen_one(r) for r in eval_data])
    ordered_all = [existing[r["task_id"]] for r in eval_data]
    samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")

    ep_res = run_evalplus_cli(ep_ds, samples_path)
    avg_nodes = round(float(np.mean([meta_map[r["task_id"]]["num_nodes"] for r in eval_data])), 2)
    dup_tasks = sum(1 for r in eval_data if meta_map[r["task_id"]]["has_dup"])
    res = {
        "group": group,
        "benchmark": benchmark,
        **ep_res,
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-35 {group} {benchmark}] STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def score_official_clean_zero_api(out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / "official_native_clean"
    gdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {}
    for bench, ep_ds in BENCHMARKS:
        meta_path = gdir / f"{bench}_summary.json"
        if meta_path.exists():
            out[bench] = json.loads(meta_path.read_text(encoding="utf-8"))
            continue
        src = REPO_ROOT / f"results/exp01_recheck/{bench}_orig/argdesigner_{bench}_seed42_samples.jsonl"
        all_records, _ = load_benchmark(bench)
        heldout_tids = {r["task_id"] for r in all_records[TRAIN_SPLIT_SIZE:]}
        rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
        heldout_rows = [r for r in rows if r["task_id"] in heldout_tids]
        heldout_path = gdir / f"{bench}_samples.jsonl"
        heldout_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in heldout_rows) + "\n", encoding="utf-8")
        ep_res = run_evalplus_cli(ep_ds, heldout_path)
        res = {"group": "official_native_clean", "benchmark": bench, **ep_res}
        meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EXP-35 official_native_clean {bench}] 0-API STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
        out[bench] = res
    return out


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp35_evalplus_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    # Step 0: 0-API scoring of existing Official Native Clean samples
    summary["official_native_clean"] = score_official_clean_zero_api(out_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Steps 1-5: 5 test-only groups (0 training API)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for group in TEST_GROUPS:
        summary.setdefault(group, {})
        for bench, ep_ds in BENCHMARKS:
            res = await run_group_benchmark(group, bench, ep_ds, sm, out_dir)
            summary[group][bench] = res
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-35] ALL STRICT EVALPLUS ALIGNMENT GROUPS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
