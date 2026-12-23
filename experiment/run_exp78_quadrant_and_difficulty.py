#!/usr/bin/env python3
"""
EXP-78 (0-API): Four-Quadrant Outcome Transition Matrix (W->C Rescue vs. C->W Harm)
and Within-Dataset Difficulty Stratification across all 5 Domains (996 Held-Out Tasks).

Benchmarked against E2-Explainer (four-quadrant outcome transitions),
ACTS (IG>0 vs. IG~0 regime stratification), and GraphScout (Easy/Hard adaptive sizing).
Zero API calls; reads exclusively from verified saved per-task evaluation files.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
OUT_DIR = RESULTS / "exp78_quadrant_difficulty"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "STHeiti", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_evalplus_strict(eval_json: Path, samples_jsonl: Path) -> Tuple[List[str], np.ndarray]:
    tids = [json.loads(l)["task_id"] for l in samples_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = json.loads(eval_json.read_text(encoding="utf-8"))["eval"]
    arr = np.array(
        [1 if (ev[t] and ev[t][0]["base_status"] == "pass" and ev[t][0]["plus_status"] == "pass") else 0 for t in tids],
        dtype=np.int32,
    )
    return tids, arr


def load_evalplus_plus(eval_json: Path, samples_jsonl: Path) -> Tuple[List[str], np.ndarray]:
    tids = [json.loads(l)["task_id"] for l in samples_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = json.loads(eval_json.read_text(encoding="utf-8"))["eval"]
    arr = np.array(
        [1 if (ev[t] and ev[t][0]["plus_status"] == "pass") else 0 for t in tids],
        dtype=np.int32,
    )
    return tids, arr


def load_vanilla_list(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for k in ("results", "records", "per_task", "items"):
            if k in data and isinstance(data[k], list):
                return data[k]
    return data


def quadrant_stats(ours: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    assert len(ours) == len(ref), f"Length mismatch: {len(ours)} vs {len(ref)}"
    n = len(ours)
    cc = int(np.sum((ref == 1) & (ours == 1)))
    ww = int(np.sum((ref == 0) & (ours == 0)))
    wc = int(np.sum((ref == 0) & (ours == 1)))  # Rescued
    cw = int(np.sum((ref == 1) & (ours == 0)))  # Harmed
    n_wrong_ref = int(np.sum(ref == 0))
    n_right_ref = int(np.sum(ref == 1))
    return {
        "n": n,
        "ours_acc": round(float(ours.mean()) * 100.0, 2),
        "ref_acc": round(float(ref.mean()) * 100.0, 2),
        "delta": round(float(ours.mean() - ref.mean()) * 100.0, 2),
        "C_to_C": cc,
        "W_to_W": ww,
        "W_to_C_rescue": wc,
        "C_to_W_harm": cw,
        "net_rescued": wc - cw,
        "rescue_rate_of_ref_wrong": round(wc / max(n_wrong_ref, 1) * 100.0, 2),
        "harm_rate_of_ref_right": round(cw / max(n_right_ref, 1) * 100.0, 2),
        "rescue_to_harm_ratio": round(wc / max(cw, 1), 2) if cw > 0 else float("inf"),
    }


def main() -> None:
    v_dir = RESULTS / "exp74b_strict_vanilla_t1"

    # 1. HumanEval+ (124, Strict base&&plus matching Table 2)
    he_tids, he_ours = load_evalplus_strict(
        RESULTS / "exp36_code_plus_aligned/humaneval_plus/humaneval_plus_eval_samples_padded_eval_results.json",
        RESULTS / "exp36_code_plus_aligned/humaneval_plus/humaneval_plus_eval_samples.jsonl",
    )
    _, he_arg = load_evalplus_strict(
        RESULTS / "exp35_evalplus_full/official_native_clean/humaneval_plus_samples_padded_eval_results.json",
        RESULTS / "exp35_evalplus_full/official_native_clean/humaneval_plus_samples.jsonl",
    )
    he_v_tids, he_van = load_evalplus_strict(
        v_dir / "strict_humaneval_plus_vanilla_t0_samples_eval_results.json",
        v_dir / "strict_humaneval_plus_vanilla_t0_samples.jsonl",
    )
    # Align Vanilla to he_tids order
    he_v_map = dict(zip(he_v_tids, he_van))
    he_van_aligned = np.array([he_v_map[t] for t in he_tids], dtype=np.int32)

    # 2. MBPP+ (338, Strict base&&plus matching Table 2)
    mb_tids, mb_ours = load_evalplus_strict(
        RESULTS / "exp41_mbpp_assert_fix/exp36_mbpp_fixed/mbpp_plus_samples_padded_eval_results.json",
        RESULTS / "exp41_mbpp_assert_fix/exp36_mbpp_fixed/mbpp_plus_samples.jsonl",
    )
    _, mb_arg = load_evalplus_strict(
        RESULTS / "exp41_mbpp_assert_fix/official_native_mbpp_fixed/mbpp_plus_samples_padded_eval_results.json",
        RESULTS / "exp41_mbpp_assert_fix/official_native_mbpp_fixed/mbpp_plus_samples.jsonl",
    )
    mb_v_tids, mb_van = load_evalplus_strict(
        v_dir / "strict_mbpp_plus_vanilla_t0_samples_eval_results.json",
        v_dir / "strict_mbpp_plus_vanilla_t0_samples.jsonl",
    )
    mb_v_map = dict(zip(mb_v_tids, mb_van))
    mb_van_aligned = np.array([mb_v_map[t] for t in mb_tids], dtype=np.int32)

    # 3. AQuA-RAT (214)
    aq_ours_rows = json.loads((RESULTS / "exp38_aqua_clean_roles/aqua_eval_per_task.json").read_text(encoding="utf-8"))
    aq_arg_rows = [
        x for x in json.loads((RESULTS / "exp01_recheck/aqua_orig/argdesigner_aqua_seed42.json").read_text(encoding="utf-8"))
        if x.get("Phase") == "eval"
    ]
    aq_van_rows = load_vanilla_list(v_dir / "strict_aqua_vanilla_t0.json")
    aq_ours = np.array([int(round(float(x["acc"]))) for x in aq_ours_rows], dtype=np.int32)
    aq_arg = np.array([1 if x["Solved"] else 0 for x in aq_arg_rows], dtype=np.int32)
    aq_van = np.array([1 if (x.get("Solved") or x.get("solved") or x.get("correct") or float(x.get("acc", 0)) >= 0.5) else 0 for x in aq_van_rows], dtype=np.int32)

    # 4. MMLU-Pro (160)
    mm_ours_rows = json.loads((RESULTS / "exp18_mmlu_pro/mmlu_pro_exp18_per_task.json").read_text(encoding="utf-8"))
    mm_arg_rows = [
        x for x in json.loads((RESULTS / "exp01_recheck/mmlu_pro_orig/argdesigner_mmlu_pro_seed42.json").read_text(encoding="utf-8"))
        if x.get("Phase") == "eval"
    ]
    mm_van_rows = load_vanilla_list(v_dir / "strict_mmlu_pro_vanilla_t0.json")
    mm_ours = np.array([int(round(float(x["acc"]))) for x in mm_ours_rows], dtype=np.int32)
    mm_arg = np.array([1 if x["Solved"] else 0 for x in mm_arg_rows], dtype=np.int32)
    mm_van = np.array([1 if (x.get("Solved") or x.get("solved") or x.get("correct") or float(x.get("acc", 0)) >= 0.5) else 0 for x in mm_van_rows], dtype=np.int32)

    # 5. HotpotQA (160, EM)
    hp_ours_rows = json.loads((RESULTS / "exp54_hotpotqa_clean5_em_align/per_task.json").read_text(encoding="utf-8"))
    hp_arg_cands = list(RESULTS.rglob("*argdesigner_hotpotqa_seed42.json"))
    hp_arg_rows = [x for x in json.loads(hp_arg_cands[0].read_text(encoding="utf-8")) if x.get("Phase") == "eval"]
    hp_van_rows = load_vanilla_list(v_dir / "strict_hotpotqa_vanilla_t0.json")
    hp_ours = np.array([int(round(float(x.get("em", 0)))) for x in hp_ours_rows], dtype=np.int32)
    hp_arg = np.array([1 if (x.get("Solved") or float(x.get("EM", x.get("em", 0))) >= 0.5) else 0 for x in hp_arg_rows], dtype=np.int32)
    hp_van = np.array([1 if (x.get("Solved") or x.get("solved") or float(x.get("em", x.get("EM", 0))) >= 0.5) else 0 for x in hp_van_rows], dtype=np.int32)

    domain_data = {
        "HumanEval+": (he_ours, he_van_aligned, he_arg),
        "MBPP+": (mb_ours, mb_van_aligned, mb_arg),
        "AQuA-RAT": (aq_ours, aq_van, aq_arg),
        "MMLU-Pro": (mm_ours, mm_van, mm_arg),
        "HotpotQA": (hp_ours, hp_van, hp_arg),
    }

    vs_vanilla: Dict[str, Any] = {}
    vs_arg: Dict[str, Any] = {}
    for dname, (o, v, a) in domain_data.items():
        vs_vanilla[dname] = quadrant_stats(o, v)
        vs_arg[dname] = quadrant_stats(o, a)

    all_o = np.concatenate([v[0] for v in domain_data.values()])
    all_v = np.concatenate([v[1] for v in domain_data.values()])
    all_a = np.concatenate([v[2] for v in domain_data.values()])
    vs_vanilla["Pooled_996"] = quadrant_stats(all_o, all_v)
    vs_arg["Pooled_996"] = quadrant_stats(all_o, all_a)

    # Part B: Within-dataset Difficulty Stratification on MBPP+ (338 tasks)
    mb_meta = json.loads((RESULTS / "exp41_mbpp_assert_fix/exp36_mbpp_fixed/meta_per_task.json").read_text(encoding="utf-8"))
    mb_nodes = np.array([int(mb_meta[t]["num_nodes"]) for t in mb_tids], dtype=np.int32)

    tiers = {
        "Compact (2 nodes)": mb_nodes == 2,
        "Medium (3 nodes)": mb_nodes == 3,
        "Full (4-5 nodes)": mb_nodes >= 4,
    }
    mbpp_tier_stats: Dict[str, Any] = {}
    for tname, mask in tiers.items():
        n_t = int(mask.sum())
        o_acc = float(mb_ours[mask].mean()) * 100.0
        v_acc = float(mb_van_aligned[mask].mean()) * 100.0
        a_acc = float(mb_arg[mask].mean()) * 100.0
        wc = int(np.sum((mb_van_aligned[mask] == 0) & (mb_ours[mask] == 1)))
        cw = int(np.sum((mb_van_aligned[mask] == 1) & (mb_ours[mask] == 0)))
        mbpp_tier_stats[tname] = {
            "count": n_t,
            "share_pct": round(n_t / len(mb_tids) * 100.0, 1),
            "vanilla_acc": round(v_acc, 2),
            "arg_acc": round(a_acc, 2),
            "orthodag_acc": round(o_acc, 2),
            "gain_vs_vanilla": round(o_acc - v_acc, 2),
            "W_to_C": wc,
            "C_to_W": cw,
        }

    # Regime stratification (ACTS-style): Easy (Vanilla=Pass) vs Hard (Vanilla=Fail)
    regime_stats = {}
    for rname, mask in [("Easy (Vanilla Pass)", mb_van_aligned == 1), ("Hard (Vanilla Fail)", mb_van_aligned == 0)]:
        regime_stats[rname] = {
            "count": int(mask.sum()),
            "avg_nodes": round(float(mb_nodes[mask].mean()), 2),
            "pct_4plus_nodes": round(float(np.mean(mb_nodes[mask] >= 4)) * 100.0, 1),
            "orthodag_acc": round(float(mb_ours[mask].mean()) * 100.0, 2),
            "arg_acc": round(float(mb_arg[mask].mean()) * 100.0, 2),
        }

    # Regime stratification across ALL 996 tasks (ACTS-style Easy vs Hard)
    all_regime_stats = {}
    for rname, mask in [("Easy_Vanilla_Pass_996", all_v == 1), ("Hard_Vanilla_Fail_996", all_v == 0)]:
        all_regime_stats[rname] = {
            "count": int(mask.sum()),
            "orthodag_acc": round(float(all_o[mask].mean()) * 100.0, 2),
            "arg_acc": round(float(all_a[mask].mean()) * 100.0, 2),
            "delta_vs_arg": round(float(all_o[mask].mean() - all_a[mask].mean()) * 100.0, 2),
        }

    report = {
        "vs_vanilla_T1": vs_vanilla,
        "vs_arg_designer": vs_arg,
        "all_996_difficulty_regime": all_regime_stats,
        "mbpp_tier_stratification": mbpp_tier_stats,
        "mbpp_difficulty_regime": regime_stats,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # Plot 2-panel publication figure
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.065, right=0.98, top=0.83, bottom=0.17)

    c_rescue = "#2E6F7E"
    c_harm = "#C25B4E"
    c_van = "#8B95A1"
    c_arg = "#D49B54"

    # Panel (a): 5-Domain Four-Quadrant W->C Rescue vs C->W Harm (OrthoDAG vs Vanilla T=1.0)
    ax = axes[0]
    dnames = ["HumanEval+", "MBPP+", "AQuA-RAT", "MMLU-Pro", "HotpotQA"]
    rescues = [vs_vanilla[d]["W_to_C_rescue"] for d in dnames]
    harms = [vs_vanilla[d]["C_to_W_harm"] for d in dnames]
    x = np.arange(len(dnames))
    w = 0.36
    b1 = ax.bar(x - w / 2, rescues, width=w, color=c_rescue, edgecolor="white", label="W→C 纠错救回题数 (Rescue ↑)")
    b2 = ax.bar(x + w / 2, harms, width=w, color=c_harm, edgecolor="white", label="C→W 协同误伤题数 (Harm ↓)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"+{int(b.get_height())}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=c_rescue)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"-{int(b.get_height())}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=c_harm)
    ax.set_title("(a) 5 域 996 题四象限转移：OrthoDAG vs. 同温 Vanilla", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(dnames, fontsize=8.8)
    ax.set_ylabel("题目数量 (Tasks)", fontsize=9.5)
    ax.set_ylim(0, max(rescues) * 1.22)
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel (b): ACTS-style Easy (Vanilla Pass) vs Hard (Vanilla Fail) Regime Comparison across 996 tasks + MBPP+
    ax = axes[1]
    groups = [
        f"全量 996 题\n简单体制 (n={all_regime_stats['Easy_Vanilla_Pass_996']['count']})",
        f"全量 996 题\n高难体制 (n={all_regime_stats['Hard_Vanilla_Fail_996']['count']})",
        f"MBPP+ 338 题\n简单体制 (n={regime_stats['Easy (Vanilla Pass)']['count']})",
        f"MBPP+ 338 题\n高难体制 (n={regime_stats['Hard (Vanilla Fail)']['count']})",
    ]
    arg_vals = [
        all_regime_stats["Easy_Vanilla_Pass_996"]["arg_acc"],
        all_regime_stats["Hard_Vanilla_Fail_996"]["arg_acc"],
        regime_stats["Easy (Vanilla Pass)"]["arg_acc"],
        regime_stats["Hard (Vanilla Fail)"]["arg_acc"],
    ]
    ours_vals = [
        all_regime_stats["Easy_Vanilla_Pass_996"]["orthodag_acc"],
        all_regime_stats["Hard_Vanilla_Fail_996"]["orthodag_acc"],
        regime_stats["Easy (Vanilla Pass)"]["orthodag_acc"],
        regime_stats["Hard (Vanilla Fail)"]["orthodag_acc"],
    ]
    x2 = np.arange(len(groups))
    w2 = 0.34
    r1 = ax.bar(x2 - w2 / 2, arg_vals, width=w2, color=c_arg, edgecolor="white", label="原生 ARG-Designer")
    r2 = ax.bar(x2 + w2 / 2, ours_vals, width=w2, color=c_rescue, edgecolor="white", label="本文 OrthoDAG")
    for b in r1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9C6B28")
    for b in r2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=c_rescue)
    ax.set_title("(b) 简单体制保真度 (C→C) 与高难体制救回率 (W→C)", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks(x2)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylabel("准确率 / 救回率 (%)", fontsize=9.5)
    ax.set_ylim(0.0, 116.0)
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)

    fig_path = REPO_ROOT / "docs/figures/fig_quadrant_difficulty.png"
    fig.savefig(fig_path, dpi=300)
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
