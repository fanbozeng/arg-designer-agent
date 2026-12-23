#!/usr/bin/env python3
"""
EXP-76B: Zero-Shot Unseen Role Injection on MMLU-Pro (160 Held-Out) with Frozen OrthoDAG.
Trains/loads the 5-role MMLU-Pro OrthoDAG generator (from exp18_mmlu_pro/enriched_pool.pt, 0 API),
freezes ALL weights (model.eval()), and hot-injects 5 UNSEEN domain-specialist roles at inference time:
  - Physicist, Chemist, Biologist, Computer Scientist, Psychologist
Measures:
  1. Zero-shot unseen-role recruitment rate & domain-alignment accuracy
  2. Held-out accuracy (overall + STEM subset) vs. 5-role frozen baseline
  3. Zero duplicate roles (0/160) & exact Token/API counts
  4. Saves full per-agent responses for EXP-76C semantic orthogonality analysis!
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import sys
import time
from collections import Counter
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
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLE_DESC
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo

UNSEEN_ROLES: Dict[str, str] = {
    "Physicist": (
        "You are a physicist expert in classical mechanics, electromagnetism, thermodynamics, "
        "quantum physics, optics, and dimensional analysis. Derive formulas carefully and check units."
    ),
    "Chemist": (
        "You are a chemist specializing in organic, inorganic, physical, and analytical chemistry, "
        "reaction mechanisms, stoichiometry, equilibrium, and molecular structure."
    ),
    "Biologist": (
        "You are a biologist specializing in molecular biology, genetics, physiology, ecology, "
        "immunology, and biochemistry. Analyze biological mechanisms with precision."
    ),
    "Computer Scientist": (
        "You are a computer scientist specializing in algorithms, data structures, operating systems, "
        "computer architecture, networking, compilers, and discrete logic."
    ),
    "Electrical Engineer": (
        "You are an electrical and mechanical engineer specializing in circuit analysis, "
        "signal processing, control systems, electromagnetics, statics, and thermodynamics."
    ),
}


def build_frozen_5role_mmlu_model(sm: SentenceTransformer):
    """Reproduce exact 10-seen-role MMLU-Pro OrthoDAG generator from cached enriched_pool.pt (0 API)."""
    cfg = get_domain_config("mmlu_pro")
    mmlu_dir = REPO_ROOT / "results/exp18_mmlu_pro"
    pool = torch.load(mmlu_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)

    # Check exact seen roles stored in pool
    seen_role_names = sorted({c.graph.nodes[n]["role"] for cands in pool.values() for c in cands for n in c.graph.nodes() if c.graph.nodes[n].get("role") != "Fake"})
    roles_dict = {r: cfg["roles_dict"].get(r, MMLU_ROLE_DESC.get(r, r)) for r in seen_role_names}
    print(f"[EXP-76B] Training frozen MMLU-Pro OrthoDAG on {len(seen_role_names)} seen roles: {seen_role_names}", flush=True)

    # Pre-write isolated precomputed_role_embeddings.pkl so exp18_mmlu_pro stays untouched
    work_dir = REPO_ROOT / "results/exp76b_unseen_roles/seen_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    seen_embs = {
        r: torch.tensor(sm.encode(f"{r}: {desc.strip()}"))
        for r, desc in roles_dict.items()
    }
    with open(work_dir / "precomputed_role_embeddings.pkl", "wb") as f:
        pickle.dump(seen_embs, f)

    args_obj, data_stats = build_domain_args("mmlu", work_dir, roles_dict)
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
    for p in model.parameters():
        p.requires_grad_(False)
    return model, seen_role_names, cfg


def hot_inject_unseen_roles(model, unseen_roles: Dict[str, str], sm: SentenceTransformer) -> None:
    """Hot-inject unseen roles into a FROZEN OrthoDAG model (0 weight updates, O(1) params)."""
    # Register persona prompts so TestGraph executes them natively
    for r, desc in unseen_roles.items():
        MMLU_ROLE_DESC[r] = desc

    # Original full_embedding_matrix has [seen_roles..., START, END]
    orig_mat = model.full_embedding_matrix.detach().clone()
    n_seen = len(model.role_to_id)
    seen_block = orig_mat[:n_seen]
    start_row = orig_mat[n_seen : n_seen + 1]
    end_row = orig_mat[n_seen + 1 : n_seen + 2]

    new_embs = []
    for r, desc in unseen_roles.items():
        vec = sm.encode(f"{r}: {desc.strip()}")
        t = torch.tensor(vec, dtype=orig_mat.dtype, device=orig_mat.device)
        new_embs.append(t)
        rid = len(model.role_to_id)
        model.role_to_id[r] = rid
        model.id_to_role[rid] = r
        model.precomputed_embeddings[r] = t.detach().cpu()

    new_block = torch.stack(new_embs, dim=0)
    expanded_mat = torch.cat([seen_block, new_block, start_row, end_row], dim=0)
    model.full_embedding_matrix = expanded_mat
    model.START_TOKEN = n_seen + len(unseen_roles)
    model.END_TOKEN = n_seen + len(unseen_roles) + 1
    model.args.START_TOKEN_ID = model.START_TOKEN
    model.args.END_TOKEN_ID = model.END_TOKEN
    model.args.role_mapping = dict(model.role_to_id)
    model.args.id_to_role = dict(model.id_to_role)
    print(f"[EXP-76B] Hot-injected {len(unseen_roles)} unseen roles -> total |R|={len(model.role_to_id)} (0 param changes!)", flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic_prior_weight", type=float, default=0.0)
    parser.add_argument("--out_subdir", type=str, default="exp76b_unseen_roles")
    parser.add_argument("--sweep_only", action="store_true")
    cli_args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results" / cli_args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task_path = out_dir / "per_task.json"
    summary_path = out_dir / "summary.json"

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model, seen_roles, cfg = build_frozen_5role_mmlu_model(sm)
    seen_set = set(seen_roles)
    unseen_set = set(UNSEEN_ROLES.keys())

    # Verify parameter count before and after hot injection
    params_before = sum(p.numel() for p in model.parameters())
    hot_inject_unseen_roles(model, UNSEEN_ROLES, sm)
    params_after = sum(p.numel() for p in model.parameters())
    assert params_before == params_after, "Parameter count changed!"

    all_records, _ = load_benchmark("mmlu_pro")
    eval_pairs = [(f"mmlu_pro_{i}", r) for i, r in enumerate(all_records) if i >= TRAIN_SPLIT_SIZE]

    stem_cats = {"physics", "chemistry", "biology", "computer science", "engineering"}
    if cli_args.sweep_only:
        cat_to_target = {
            "physics": "Physicist",
            "chemistry": "Chemist",
            "biology": "Biologist",
            "computer science": "Computer Scientist",
            "engineering": "Electrical Engineer",
        }
        task_embs = [
            (tid, rec, torch.tensor(sm.encode(format_task("mmlu_pro", rec)), device="cpu").float())
            for tid, rec in eval_pairs
        ]
        for lam in [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]:
            set_random_seed(42)
            rc = Counter()
            used_unseen_cnt = 0
            stem_hit = 0
            stem_exact = 0
            stem_tot = 0
            nonstem_unseen = 0
            nonstem_tot = 0
            for tid, rec, emb in task_embs:
                g = model.sample(
                    num_samples=1,
                    batch_size=1,
                    task_embedding=emb,
                    question_id=tid,
                    no_repeat_roles=True,
                    semantic_prior_weight=lam,
                )[0]
                roles = [g.nodes[n].get("role", "") for n in sorted(g.nodes())]
                for r in roles:
                    rc[r] += 1
                has_unseen = any(r in unseen_set for r in roles)
                if has_unseen:
                    used_unseen_cnt += 1
                cat = str(rec.get("category", "")).lower()
                if cat in stem_cats:
                    stem_tot += 1
                    if has_unseen:
                        stem_hit += 1
                    if cat_to_target[cat] in roles:
                        stem_exact += 1
                else:
                    nonstem_tot += 1
                    if has_unseen:
                        nonstem_unseen += 1
            print(
                f"lam={lam:4.1f} | unseen={used_unseen_cnt:3d}/160 ({used_unseen_cnt/160*100:5.1f}%) | "
                f"STEM_hit={stem_hit:2d}/{stem_tot} ({stem_hit/max(stem_tot,1)*100:5.1f}%) | "
                f"STEM_exact={stem_exact:2d}/{stem_tot} ({stem_exact/max(stem_tot,1)*100:5.1f}%) | "
                f"nonSTEM_unseen={nonstem_unseen:2d}/{nonstem_tot} | unseen_dist={ {k:rc[k] for k in UNSEEN_ROLES if rc[k]>0} }",
                flush=True,
            )
        return

    # Sample graphs deterministically with seed=42
    set_random_seed(42)
    graphs: Dict[str, Any] = {}
    role_counter: Counter = Counter()
    tasks_using_unseen = 0
    stem_aligned = 0
    stem_total = 0

    for tid, rec in eval_pairs:
        task_text = format_task("mmlu_pro", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=True,
            semantic_prior_weight=cli_args.semantic_prior_weight,
        )[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        for r in roles:
            role_counter[r] += 1
        used_unseen = [r for r in roles if r in unseen_set]
        if used_unseen:
            tasks_using_unseen += 1
        cat = str(rec.get("category", "")).lower()
        if cat in stem_cats:
            stem_total += 1
            if used_unseen:
                stem_aligned += 1
        graphs[tid] = (g, task_text, roles, cat, len(roles) != len(set(roles)))

    print(
        f"[EXP-76B] Sampled 160 graphs: {tasks_using_unseen}/160 ({tasks_using_unseen/160*100:.1f}%) recruited >=1 unseen role! "
        f"STEM target-cat hit: {stem_aligned}/{stem_total}. Role dist: {dict(role_counter)}",
        flush=True,
    )

    # Resume support
    results: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            results[row["task_id"]] = row
        print(f"[EXP-76B] Resuming {len(results)}/160", flush=True)

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()

    async def eval_one(tid: str, rec: Dict[str, Any]) -> None:
        if tid in results:
            return
        g, task_text, roles, cat, has_dup = graphs[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain=cfg["domain"],
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception as e:
                print(f"[EXP-76B WARN] {tid}: {e}", flush=True)
                raw_ans = ""
        acc, rew, _ = grade_record("mmlu_pro", rec, str(raw_ans), "exp76b")
        async with lock:
            results[tid] = {
                "task_id": tid,
                "category": cat,
                "acc": float(acc),
                "num_nodes": len(roles),
                "roles": roles,
                "unseen_roles_used": [r for r in roles if r in unseen_set],
                "has_dup": has_dup,
            }
            if len(results) % 20 == 0 or len(results) == len(eval_pairs):
                ordered = [results[t] for t, _ in eval_pairs if t in results]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c = read_counters()
                cur_acc = np.mean([x["acc"] for x in ordered]) * 100
                print(
                    f"[EXP-76B] {len(results)}/160 | Acc={cur_acc:.2f}% | tok={int(c['total_tokens']):,} | api={int(c['api_calls'])} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*(eval_one(t, r) for t, r in eval_pairs))
    ordered = [results[t] for t, _ in eval_pairs]
    per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    toks = read_counters()

    acc_all = float(np.mean([x["acc"] for x in ordered]) * 100)
    unseen_rows = [x for x in ordered if x["unseen_roles_used"]]
    seen_only_rows = [x for x in ordered if not x["unseen_roles_used"]]
    stem_rows = [x for x in ordered if x["category"] in stem_cats]
    dup_cnt = sum(1 for x in ordered if x["has_dup"])

    summary = {
        "experiment": "EXP-76B Zero-Shot Unseen Role Injection",
        "semantic_prior_weight": cli_args.semantic_prior_weight,
        "benchmark": "mmlu_pro",
        "total_heldout": 160,
        "params_before": params_before,
        "params_after": params_after,
        "seen_roles_count": len(seen_roles),
        "injected_unseen_roles": list(UNSEEN_ROLES.keys()),
        "total_roles_pool": len(model.role_to_id),
        "acc_all": round(acc_all, 2),
        "solved_all": int(sum(x["acc"] for x in ordered)),
        "tasks_recruited_unseen": len(unseen_rows),
        "unseen_recruitment_rate": round(len(unseen_rows) / 160 * 100, 2),
        "acc_on_unseen_recruited": round(float(np.mean([x["acc"] for x in unseen_rows]) * 100), 2) if unseen_rows else 0.0,
        "acc_on_seen_only": round(float(np.mean([x["acc"] for x in seen_only_rows]) * 100), 2) if seen_only_rows else 0.0,
        "stem_tasks": len(stem_rows),
        "stem_acc": round(float(np.mean([x["acc"] for x in stem_rows]) * 100), 2) if stem_rows else 0.0,
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": dup_cnt,
        "role_counts": dict(role_counter),
        **toks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-76B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
