"""EXP-43: 0-API Statistical Significance (Paired Bootstrap & McNemar), Generator Overhead, Role Diversity & Case Studies.

Computes publication-grade statistical tests and system-efficiency metrics directly from existing
saved per-task evaluation files across all 5 domains (996 held-out tasks). Zero API calls.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp23b_official_robustness import load_native_model
from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


def paired_bootstrap_ci(
    ours: np.ndarray,
    base: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(ours)
    diff = ours - base
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided paired bootstrap p-value
    p_one = float(np.mean(boot_diffs <= 0.0)) if obs >= 0 else float(np.mean(boot_diffs >= 0.0))
    p_two = min(1.0, 2.0 * p_one)
    return {
        "n": n,
        "ours_mean": round(float(ours.mean()) * 100.0, 2),
        "base_mean": round(float(base.mean()) * 100.0, 2),
        "delta": round(obs * 100.0, 2),
        "ci95_lo": round(float(lo) * 100.0, 2),
        "ci95_hi": round(float(hi) * 100.0, 2),
        "p_value": round(p_two, 5),
    }


def mcnemar_exact_p(ours_bin: np.ndarray, base_bin: np.ndarray) -> Dict[str, Any]:
    b = int(np.sum((ours_bin >= 0.5) & (base_bin < 0.5)))  # ours right, base wrong
    c = int(np.sum((ours_bin < 0.5) & (base_bin >= 0.5)))  # ours wrong, base right
    n_disc = b + c
    if n_disc == 0:
        return {"ours_only": b, "base_only": c, "mcnemar_p": 1.0}
    k = min(b, c)
    p = 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
    return {"ours_only": b, "base_only": c, "mcnemar_p": round(min(1.0, p), 5)}


def load_evalplus_binary(eval_json: Path, samples_jsonl: Path) -> Tuple[List[str], np.ndarray]:
    tids = [json.loads(l)["task_id"] for l in samples_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = json.loads(eval_json.read_text(encoding="utf-8"))["eval"]
    arr = np.array(
        [1.0 if (ev[t] and ev[t][0]["base_status"] == "pass" and ev[t][0]["plus_status"] == "pass") else 0.0 for t in tids],
        dtype=np.float64,
    )
    return tids, arr


def main() -> None:
    root = REPO_ROOT / "results"
    out_dir = root / "exp43_stats_overhead_casestudy"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load per-task scores across ALL 5 domains (996 tasks) for Ours vs Official Native ARG-Designer
    # HumanEval+ (124, Strict Plus)
    he_tids, he_ours = load_evalplus_binary(
        root / "exp36_code_plus_aligned/humaneval_plus/humaneval_plus_eval_samples_padded_eval_results.json",
        root / "exp36_code_plus_aligned/humaneval_plus/humaneval_plus_eval_samples.jsonl",
    )
    _, he_off = load_evalplus_binary(
        root / "exp35_evalplus_full/official_native_clean/humaneval_plus_samples_padded_eval_results.json",
        root / "exp35_evalplus_full/official_native_clean/humaneval_plus_samples.jsonl",
    )

    # MBPP+ (338, Strict Plus, fixed assert)
    mb_tids, mb_ours = load_evalplus_binary(
        root / "exp41_mbpp_assert_fix/exp36_mbpp_fixed/mbpp_plus_samples_padded_eval_results.json",
        root / "exp41_mbpp_assert_fix/exp36_mbpp_fixed/mbpp_plus_samples.jsonl",
    )
    _, mb_off = load_evalplus_binary(
        root / "exp41_mbpp_assert_fix/official_native_mbpp_fixed/mbpp_plus_samples_padded_eval_results.json",
        root / "exp41_mbpp_assert_fix/official_native_mbpp_fixed/mbpp_plus_samples.jsonl",
    )

    # AQuA (214)
    aq_ours_rows = json.loads((root / "exp38_aqua_clean_roles/aqua_eval_per_task.json").read_text(encoding="utf-8"))
    aq_off_rows = [
        x for x in json.loads((root / "exp01_recheck/aqua_orig/argdesigner_aqua_seed42.json").read_text(encoding="utf-8"))
        if x.get("Phase") == "eval"
    ]
    aq_ours = np.array([float(x["acc"]) for x in aq_ours_rows], dtype=np.float64)
    aq_off = np.array([1.0 if x["Solved"] else 0.0 for x in aq_off_rows], dtype=np.float64)

    # MMLU-Pro (160)
    mm_ours_rows = json.loads((root / "exp18_mmlu_pro/mmlu_pro_exp18_per_task.json").read_text(encoding="utf-8"))
    mm_off_rows = [
        x for x in json.loads((root / "exp01_recheck/mmlu_pro_orig/argdesigner_mmlu_pro_seed42.json").read_text(encoding="utf-8"))
        if x.get("Phase") == "eval"
    ]
    mm_ours = np.array([float(x["acc"]) for x in mm_ours_rows], dtype=np.float64)
    mm_off = np.array([1.0 if x["Solved"] else 0.0 for x in mm_off_rows], dtype=np.float64)

    # HotpotQA (160, F1)
    hp_ours_rows = json.loads((root / "exp28_from_scratch/hotpotqa/hotpotqa_per_task.json").read_text(encoding="utf-8"))
    hp_off_path = root / "exp01_official_baseline/argdesigner_hotpotqa_seed42.json"
    if not hp_off_path.exists():
        cands = list(root.rglob("*argdesigner_hotpotqa_seed42.json"))
        hp_off_path = cands[0]
    hp_off_rows = [x for x in json.loads(hp_off_path.read_text(encoding="utf-8")) if x.get("Phase") == "eval"]
    hp_ours = np.array([float(x.get("reward", x.get("f1", x.get("F1", 0.0)))) for x in hp_ours_rows], dtype=np.float64)
    hp_off = np.array([float(x.get("F1", x.get("f1", 0.0))) for x in hp_off_rows], dtype=np.float64)

    domains = {
        "humaneval_plus": (he_ours, he_off, True),
        "mbpp_plus": (mb_ours, mb_off, True),
        "aqua": (aq_ours, aq_off, True),
        "mmlu_pro": (mm_ours, mm_off, True),
        "hotpotqa_f1": (hp_ours, hp_off, False),
    }

    sig_results: Dict[str, Any] = {}
    for name, (o_arr, b_arr, is_bin) in domains.items():
        res = paired_bootstrap_ci(o_arr, b_arr)
        if is_bin:
            res.update(mcnemar_exact_p(o_arr, b_arr))
        sig_results[name] = res

    # Pooled 996-task paired bootstrap + stratified 5-domain macro bootstrap
    all_ours = np.concatenate([v[0] for v in domains.values()])
    all_off = np.concatenate([v[1] for v in domains.values()])
    sig_results["pooled_996"] = paired_bootstrap_ci(all_ours, all_off)

    # Stratified 5-domain macro average bootstrap (10,000 resamples)
    rng = np.random.default_rng(42)
    macro_diffs = np.zeros(10000, dtype=np.float64)
    for o_arr, b_arr, _ in domains.values():
        n = len(o_arr)
        idx = rng.integers(0, n, size=(10000, n))
        macro_diffs += (o_arr - b_arr)[idx].mean(axis=1) / len(domains)
    obs_macro = float(np.mean([v[0].mean() - v[1].mean() for v in domains.values()]))
    lo_m, hi_m = np.percentile(macro_diffs, [2.5, 97.5])
    p_m = min(1.0, 2.0 * float(np.mean(macro_diffs <= 0.0)))
    sig_results["macro_5domain"] = {
        "ours_macro": round(float(np.mean([v[0].mean() for v in domains.values()])) * 100.0, 2),
        "base_macro": round(float(np.mean([v[1].mean() for v in domains.values()])) * 100.0, 2),
        "delta": round(obs_macro * 100.0, 2),
        "ci95_lo": round(float(lo_m) * 100.0, 2),
        "ci95_hi": round(float(hi_m) * 100.0, 2),
        "p_value": round(p_m, 6),
    }

    # 2. Generator Overhead Benchmark (Params, CPU training time, per-query generation latency)
    cfg = get_domain_config("humaneval_plus")
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    exp36_dir = root / "exp36_code_plus_aligned/humaneval_plus"
    args_obj, data_stats = build_domain_args("humaneval_plus", exp36_dir, clean_roles)
    pool = torch.load(exp36_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)

    set_random_seed(42)
    model_ours = make_model(args_obj, data_stats)
    params_ours = sum(p.numel() for p in model_ours.parameters())
    t_tr0 = time.perf_counter()
    train_dag_dpo(model_ours, pos_cands, pref_pairs, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15, lam_pop=0.05, seed=42)
    train_sec_ours = time.perf_counter() - t_tr0
    model_ours.eval()

    model_off = load_native_model(root / "exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/model/best_model.pth")
    params_off = sum(p.numel() for p in model_off.parameters())

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    he_recs, _ = load_benchmark("humaneval_plus")
    sample_embs = [torch.tensor(sm.encode(format_task("humaneval_plus", r)), device="cpu").float() for r in he_recs[TRAIN_SPLIT_SIZE : TRAIN_SPLIT_SIZE + 50]]

    t_inf0 = time.perf_counter()
    for i, emb in enumerate(sample_embs):
        model_ours.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=f"he_{i}", no_repeat_roles=True)
    lat_ours_ms = (time.perf_counter() - t_inf0) / len(sample_embs) * 1000.0

    t_inf1 = time.perf_counter()
    for i, emb in enumerate(sample_embs):
        model_off.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=f"he_{i}", no_repeat_roles=False)
    lat_off_ms = (time.perf_counter() - t_inf1) / len(sample_embs) * 1000.0

    overhead = {
        "ours_params": params_ours,
        "official_params": params_off,
        "delta_params": params_ours - params_off,
        "ours_cpu_train_sec": round(train_sec_ours, 2),
        "ours_gen_latency_ms": round(lat_ours_ms, 2),
        "official_gen_latency_ms": round(lat_off_ms, 2),
    }

    # 3. Case Study Extraction on MBPP+ (Ours Plus PASS with 0 dup roles vs Official Native Plus FAIL with duplicate roles)
    mb_recs, _ = load_benchmark("mbpp_plus")
    mb_eval_recs = mb_recs[TRAIN_SPLIT_SIZE:]
    mb_model_ours = make_model(*build_domain_args("mbpp_plus", root / "exp36_code_plus_aligned/mbpp_plus", clean_roles))
    mb_model_ours.load_state_dict(torch.load(root / "exp36_code_plus_aligned/mbpp_plus/exp36_model.pth", map_location="cpu", weights_only=True))
    mb_model_ours.eval()
    mb_model_off = load_native_model(root / "exp01_recheck/mbpp_plus_orig/argdesigner_work_mbpp_plus_seed42/model/best_model.pth")

    cases = []
    for i, rec in enumerate(mb_eval_recs):
        if mb_ours[i] >= 0.5 and mb_off[i] < 0.5:
            tid = rec["task_id"]
            emb = torch.tensor(sm.encode(format_task("mbpp_plus", rec)), device="cpu").float()
            g_o = mb_model_ours.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
            g_b = mb_model_off.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=False)[0]
            r_o = [g_o.nodes[n].get("role", "") for n in sorted(g_o.nodes())]
            r_b = [g_b.nodes[n].get("role", "") for n in sorted(g_b.nodes())]
            if len(r_b) != len(set(r_b)):
                cases.append({
                    "task_id": tid,
                    "entry_point": rec["entry_point"],
                    "ours_roles": r_o,
                    "ours_edges": list(g_o.edges()),
                    "official_roles": r_b,
                    "official_edges": list(g_b.edges()),
                })
            if len(cases) >= 5:
                break

    summary = {"significance": sig_results, "overhead": overhead, "case_studies": cases}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
