"""EXP-44: Paper-Polish Evaluation Suite on HumanEval+ (124 held-out, official Strict EvalPlus Plus, 0 training API).

Runs 4 publication-grade complementary experiments (isolated in results/exp44_paper_polish/, checkpointed every 20 tasks):
- Part A (3-Seed Stability): seed=43, seed=44 on EXP-36 HumanEval+ (pairs with seed=42 87.10% -> mean ± std)
- Part B (Cross-Code Zero-Shot Transfer): MBPP+ EXP-36 checkpoint evaluated zero-shot on HumanEval+ (124 tasks)
- Part C (Hyperparameter Sensitivity): lam_pop=0.00 and lam_pop=0.15 on HumanEval+ (pairs with lam_pop=0.05 87.10%)
- Part D (Cross-LLM Strict Plus): qwen-plus backbone comparing EXP-36 vs Official Native ARG-Designer on HumanEval+
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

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
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


def extract_he_code(raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
        return rec["prompt"] + "\n" + code
    return prepend_prompt_imports(rec["prompt"], code)


def build_exp44_model(tag: str) -> Tuple[Any, bool, str]:
    """Returns (model, no_repeat_roles, llm_name)."""
    cfg = get_domain_config("humaneval_plus")
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    he_dir = REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus"
    mb_dir = REPO_ROOT / "results/exp36_code_plus_aligned/mbpp_plus"

    if tag in ("seed43", "seed44", "lampop_0.00", "lampop_0.15"):
        seed = 43 if tag == "seed43" else (44 if tag == "seed44" else 42)
        lam_pop = 0.0 if tag == "lampop_0.00" else (0.15 if tag == "lampop_0.15" else 0.05)
        pool = torch.load(he_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
        pos_cands, pref_pairs, _ = build_preference_pairs(pool)
        args_obj, data_stats = build_domain_args("humaneval_plus", he_dir, clean_roles)
        set_random_seed(seed)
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
            lam_pop=lam_pop,
            seed=seed,
        )
        model.eval()
        return model, True, "qwen-flash"

    if tag == "transfer_mbpp_to_he":
        args_obj, data_stats = build_domain_args("mbpp_plus", mb_dir, clean_roles)
        model = make_model(args_obj, data_stats)
        model.load_state_dict(torch.load(mb_dir / "exp36_model.pth", map_location="cpu", weights_only=True))
        model.eval()
        return model, True, "qwen-flash"

    if tag == "qwen_plus_exp36":
        args_obj, data_stats = build_domain_args("humaneval_plus", he_dir, clean_roles)
        model = make_model(args_obj, data_stats)
        model.load_state_dict(torch.load(he_dir / "exp36_model.pth", map_location="cpu", weights_only=True))
        model.eval()
        return model, True, "qwen-plus"

    if tag == "qwen_plus_official":
        ckpt = REPO_ROOT / "results/exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/model/best_model.pth"
        return load_native_model(ckpt), False, "qwen-plus"

    raise ValueError(f"Unknown tag: {tag}")


async def run_tag(tag: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / tag
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-44] Skipping completed ({tag})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    samples_path = gdir / "humaneval_plus_samples.jsonl"
    stats_path = gdir / "meta_per_task.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-44 {tag}] Resuming {len(existing)}/124", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    cfg = get_domain_config("humaneval_plus")
    all_records, _ = load_benchmark("humaneval_plus")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    model, no_repeat_roles, llm_name = build_exp44_model(tag)
    sampled_graphs: Dict[str, Any] = {}
    for rec in eval_data:
        tid = rec["task_id"]
        task_text = format_task("humaneval_plus", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=no_repeat_roles,
        )[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, len(nodes), len(roles) != len(set(roles)))

    reset_counters()
    sem = asyncio.Semaphore(6)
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
        tg = TestGraph(domain=cfg["domain"], llm_name=llm_name, decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        sol = extract_he_code(str(raw_ans), rec)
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
                    f"[EXP-44 {tag} ({llm_name})] Done: {done_cnt}/{len(eval_data)} | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[gen_one(r) for r in eval_data])
    counters = read_counters()
    ordered_all = [existing[r["task_id"]] for r in eval_data]
    samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")

    ep_res = run_evalplus_cli("humaneval", samples_path)
    avg_nodes = round(float(np.mean([meta_map[r["task_id"]]["num_nodes"] for r in eval_data])), 2)
    dup_tasks = sum(1 for r in eval_data if meta_map[r["task_id"]]["has_dup"])
    res = {
        "tag": tag,
        "llm_name": llm_name,
        **ep_res,
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-44 {tag}] STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp44_paper_polish"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    tags = [
        "seed43",
        "seed44",
        "transfer_mbpp_to_he",
        "lampop_0.00",
        "lampop_0.15",
        "qwen_plus_exp36",
        "qwen_plus_official",
    ]
    for tag in tags:
        summary[tag] = await run_tag(tag, sm, out_dir)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-44] ALL 7 PAPER-POLISH EVALUATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
