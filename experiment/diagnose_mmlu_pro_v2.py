"""Zero-API diagnostics for MMLU-Pro DAG-DPO v2 cold-start and eval artifacts.

Reads cached local artifacts only. It never constructs an LLM client or makes
network requests. See --help for optional per-question v2 evaluation input.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.train_dag_dpo import build_preference_pairs


def load_pt(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def topology_size(candidate: Any) -> int:
    return int(candidate.graph.number_of_nodes())


def score_by_size(pool: dict[str, list[Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for candidates in pool.values():
        for c in candidates:
            n = topology_size(c)
            bucket = out.setdefault(str(n), {"correct": 0, "wrong": 0})
            bucket["correct" if c.score >= 0.5 else "wrong"] += 1
    return out


def diagnosis_a(synth_pool: dict[str, list[Any]]) -> dict[str, Any]:
    category = Counter()
    for cs in synth_pool.values():
        by_n = {topology_size(c): c.score >= 0.5 for c in cs}
        c2, c3, s4 = (by_n.get(n, False) for n in (2, 3, 4))
        if not c2 and not c3 and not s4:
            category["全错题"] += 1
        if c2:
            category["简单题（Chain-2 对）"] += 1
        if not c2 and (c3 or s4):
            category["真救回题"] += 1
        if c2 and (not c3 or not s4):
            category["负迁移题（至少一个扩展拓扑错）"] += 1
    return {
        "n_questions": len(synth_pool),
        "categories": {k: int(category[k]) for k in [
            "全错题", "简单题（Chain-2 对）", "真救回题", "负迁移题（至少一个扩展拓扑错）"
        ]},
        "candidate_results": score_by_size(synth_pool),
    }


def diagnosis_b(orig_pool: dict[str, list[Any]], synth_pool: dict[str, list[Any]]) -> dict[str, Any]:
    outputs = {}
    for label, pool in (("原30题池", orig_pool), ("合并60题池", {**orig_pool, **synth_pool})):
        _, pairs, _ = build_preference_pairs(
            {tid: [c for c in cs if topology_size(c) >= 2] for tid, cs in pool.items()},
            lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=3, seed=42,
        )
        main = [p for p in pairs if p.pair_type == "correctness"]
        counts = Counter("多节点赢少节点" if p.pos_graph.number_of_nodes() > p.neg_graph.number_of_nodes()
                         else "少节点赢多节点（含节点数相同）" for p in main)
        outputs[label] = {
            "主轨Pass/Fail偏好对总数": len(main),
            "多节点赢少节点（N_pos > N_neg）": counts["多节点赢少节点"],
            "少节点赢多节点（N_pos <= N_neg）": counts["少节点赢多节点（含节点数相同）"],
        }
    return outputs


def get(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def diagnosis_c(exp01_path: Path, v2_path: Path | None) -> dict[str, Any]:
    exp_rows = json.loads(exp01_path.read_text(encoding="utf-8"))
    if isinstance(exp_rows, dict):
        exp_rows = exp_rows.get("per_task", exp_rows.get("results", []))
    if not v2_path or not v2_path.exists():
        return {
            "status": "缺少v2逐题结果文件；仅有tier2_summary.json汇总，无法逐题对齐",
            "exp01_rows": len(exp_rows),
            "required_v2_fields": ["TaskId/task_id", "Solved/acc", "Nodes/nodes"],
            "v2_eval_path": str(v2_path) if v2_path else None,
        }
    v2_rows = json.loads(v2_path.read_text(encoding="utf-8"))
    if isinstance(v2_rows, dict):
        v2_rows = v2_rows.get("per_task", v2_rows.get("results", []))
    base = {str(get(r, "TaskId", "task_id")): r for r in exp_rows}
    v2 = {str(get(r, "TaskId", "task_id")): r for r in v2_rows}
    aligned = set(base) & set(v2)
    conservative = cheap_gain = 0
    expanded_count = expanded_correct = exp01_correct_expanded = expanded_rescue = expanded_regression = 0
    for tid in aligned:
        a, b = base[tid], v2[tid]
        a_nodes = int(get(a, "Nodes", "nodes") or 0)
        b_nodes = int(get(b, "Nodes", "nodes") or 0)
        a_ok = bool(get(a, "Solved", "solved", "acc"))
        b_ok = bool(get(b, "Solved", "solved", "acc"))
        if 3 <= b_nodes <= 4:
            expanded_count += 1
            expanded_correct += int(b_ok)
            exp01_correct_expanded += int(a_ok)
            expanded_rescue += int(b_ok and not a_ok)
            expanded_regression += int(a_ok and not b_ok)
        if a_ok and 3 <= a_nodes <= 5 and not b_ok and b_nodes == 2:
            conservative += 1
        if b_ok and b_nodes == 2 and not a_ok and 3 <= a_nodes <= 5:
            cheap_gain += 1
    return {
        "aligned_tasks": len(aligned),
        "EXP-01 3-5节点做对、v2 2节点做错（保守掉分题）": conservative,
        "v2 2节点做对、EXP-01 3-5节点做错（省钱且提分题）": cheap_gain,
        "v2扩编到3-4节点的题数": expanded_count,
        "扩编题中v2做对": expanded_correct,
        "扩编题中EXP-01做对": exp01_correct_expanded,
        "扩编题中v2相对EXP-01救回": expanded_rescue,
        "扩编题中v2相对EXP-01丢分": expanded_regression,
        "unmatched_exp01": len(set(base) - aligned),
        "unmatched_v2": len(set(v2) - aligned),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synth-pool", type=Path, default=ROOT / "results/tier2_mmlu_pro_strong/synth_cold_start_pool.pt")
    p.add_argument("--orig-pool", type=Path, default=ROOT / "results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt")
    p.add_argument("--exp01", type=Path, default=ROOT / "results/5domain_baseline/argdesigner_mmlu_pro_seed42.json")
    p.add_argument("--v2-eval", type=Path, help="v2逐题JSON（eval_variant的per_task记录；当前默认未保存）")
    p.add_argument("--output", type=Path, default=ROOT / "results/tier2_mmlu_pro_strong/zero_api_diagnostics.json")
    a = p.parse_args()

    synth, orig = load_pt(a.synth_pool), load_pt(a.orig_pool)
    report = {
        "api_calls": 0,
        "diagnosis_A_synthetic_30": diagnosis_a(synth),
        "diagnosis_B_main_preference_pairs": diagnosis_b(orig, synth),
        "diagnosis_C_exp01_vs_v2_per_question": diagnosis_c(a.exp01, a.v2_eval),
        "inputs": {"synth_pool": str(a.synth_pool), "orig_pool": str(a.orig_pool), "exp01": str(a.exp01)},
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved: {a.output}")


if __name__ == "__main__":
    main()
