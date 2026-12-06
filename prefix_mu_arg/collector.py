"""Deterministic Stratified Prefix-Tree Collector + Zero-API Dry-Run Budget Estimator."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from prefix_mu_arg.canonical import (
    CanonicalGraphKey,
    Trajectory,
    TrajectoryKey,
    dag_topological_coords,
    mask_list_to_int,
    trajectory_to_edges,
)
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder


def build_mandatory_router_menu(role_to_id: Dict[str, int]) -> Dict[str, Trajectory]:
    """Return fixed B_Router menu (Solo-Fixed, Chain-3, RefMulti-4) for MMLU/HotpotQA domains."""
    ke = role_to_id["Knowlegable Expert"]
    cr = role_to_id["Critic"]
    hi = role_to_id["Historian"]
    ma = role_to_id["Mathematician"]
    return {
        "Solo-Fixed": Trajectory(((ke, 0),)),
        "Chain-3": Trajectory(((ke, 0), (cr, 1), (hi, 2))),  # 0 -> 1 -> 2
        "RefMulti-4": Trajectory(((ke, 0), (ma, 0), (cr, 3), (ke, 4))),  # 0,1 -> 2 -> 3
    }


def plan_task_prefix_tree(
    task_emb: torch.Tensor,
    role_embs: torch.Tensor,
    branch_schedule: Sequence[int] = (2, 2, 2, 1, 1),
    mandatory_trajs: Dict[str, Trajectory] | None = None,
) -> Dict[str, object]:
    """Deterministically plan all trajectories in T_i + mandatory B_Router graphs (zero API calls).

    Args:
        task_emb: [d] mean-pooled task embedding
        role_embs: [R, d] role description embeddings
        branch_schedule: (K_0, K_1, K_2, K_3, K_4)
    """
    R = role_embs.shape[0]
    sims = F.cosine_similarity(task_emb.unsqueeze(0), role_embs, dim=-1).tolist()
    # Deterministic ranking: cosine similarity desc, tie-break role_id asc
    ranked_roles = sorted(range(R), key=lambda r: (-sims[r], r))

    trajs_by_depth: Dict[int, List[TrajectoryKey]] = {d: [] for d in range(1, len(branch_schedule) + 1)}
    expanded_by_depth: Counter[int] = Counter()

    # Depth 1 (t=0 -> 1): top K_0 roles
    k0 = min(branch_schedule[0], R)
    frontier: List[TrajectoryKey] = [((r, 0),) for r in ranked_roles[:k0]]
    trajs_by_depth[1].extend(frontier)

    # Depths 2..max_nodes
    for t in range(1, len(branch_schedule)):
        k_t = branch_schedule[t]
        next_frontier: List[TrajectoryKey] = []
        if k_t <= 0:
            break
        for parent_key in frontier:
            used_roles = {r for r, _ in parent_key}
            unused = [r for r in ranked_roles if r not in used_roles]
            pool = unused if len(unused) >= k_t else (unused + [r for r in ranked_roles if r in used_roles])

            edges = trajectory_to_edges(parent_key)
            _, _, _, front_flags = dag_topological_coords(t, edges)
            front_mask = mask_list_to_int(front_flags)

            cand_actions: List[Tuple[int, int]] = []
            # Branch 1: top unused role + all-frontier-leaf mask
            cand_actions.append((pool[0], front_mask))
            # Branch 2 (if k_t >= 2): 2nd unused role + parallel root (t=1) or last-node chain (t>=2)
            if k_t >= 2 and len(pool) >= 2:
                alt_mask = 0 if t == 1 else (1 << (t - 1))
                act2 = (pool[1], alt_mask)
                if act2 not in cand_actions:
                    cand_actions.append(act2)

            if cand_actions:
                expanded_by_depth[t] += 1
            for act in cand_actions:
                child = parent_key + (act,)
                next_frontier.append(child)
                trajs_by_depth[t + 1].append(child)
        frontier = next_frontier

    # Deduplicate all planned graphs (tree + mandatory B_Router menu) by canonical_graph_key
    tree_keys: List[TrajectoryKey] = [k for d in sorted(trajs_by_depth) for k in trajs_by_depth[d]]
    unique_canonical: Dict[CanonicalGraphKey, int] = {}  # canonical_key -> num_nodes
    for tk in tree_keys:
        tr = Trajectory(tk)
        unique_canonical[tr.canonical_graph_key()] = tr.num_nodes

    mandatory_keys: Dict[str, CanonicalGraphKey] = {}
    if mandatory_trajs:
        for name, mtr in mandatory_trajs.items():
            ck = mtr.canonical_graph_key()
            mandatory_keys[name] = ck
            unique_canonical[ck] = mtr.num_nodes

    worker_calls = sum(n for n in unique_canonical.values())
    agg_calls = sum(1 for n in unique_canonical.values() if n >= 2)

    return {
        "tree_trajs_by_depth": {d: len(v) for d, v in trajs_by_depth.items()},
        "expanded_by_depth": dict(expanded_by_depth),
        "total_tree_trajs": len(tree_keys),
        "unique_canonical_graphs": len(unique_canonical),
        "worker_api_calls": worker_calls,
        "aggregator_api_calls": agg_calls,
        "total_api_calls": worker_calls + agg_calls,
        "mandatory_keys": mandatory_keys,
    }


def run_dry_run_report(
    gdesigner_root: Path,
    branch_schedule: Tuple[int, ...] = (2, 2, 2, 1, 1),
    train_split_size: int = 40,
) -> Dict[str, object]:
    """Run zero-API dry-run budget & coverage report on HotpotQA (40) + MMLU-Pro (40)."""
    from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES

    # Use same 6 standard roles as ARG-Designer MMLU/HotpotQA (sorted)
    role_names = sorted(MMLU_ROLES.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    mandatory = build_mandatory_router_menu(role_to_id)

    encoder = FrozenMiniLMTokenEncoder()
    role_descs = [f"{r}: {MMLU_ROLES[r].strip()}" for r in role_names]
    role_embs = encoder.encode_role_descriptions(role_descs)

    benchmarks = {
        "hotpotqa": gdesigner_root / "datasets/new_benchmarks/hotpotqa_200.jsonl",
        "mmlu_pro": gdesigner_root / "datasets/mmlu_pro/mmlu_pro_200.jsonl",
    }

    report: Dict[str, object] = {"branch_schedule": list(branch_schedule), "domains": {}}
    grand_unique = 0
    grand_worker = 0
    grand_agg = 0

    for bname, path in benchmarks.items():
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][:train_split_size]
        items = [{"task_id": r.get("id", r.get("question_id", f"{bname}_{i}")), "rec": r} for i, r in enumerate(records)]
        tr_items, va_items = group_split_by_task_id(items, val_ratio=0.2, seed=42)

        dom_trajs_depth: Counter[int] = Counter()
        dom_exp_depth: Counter[int] = Counter()
        dom_unique = 0
        dom_worker = 0
        dom_agg = 0
        router_cov_train: Counter[str] = Counter()
        router_cov_val: Counter[str] = Counter()
        val_ids = {x["task_id"] for x in va_items}

        for it in items:
            rec = it["rec"]
            text = rec["question"] if bname == "hotpotqa" else f"{rec['question']} " + " ".join(rec.get("options", []))
            h_tok, m_x = encoder.encode_task_tokens(text)
            task_emb = (h_tok * m_x.unsqueeze(-1)).sum(dim=0) / m_x.sum().clamp(min=1.0)
            plan = plan_task_prefix_tree(task_emb, role_embs, branch_schedule=branch_schedule, mandatory_trajs=mandatory)

            for d, cnt in plan["tree_trajs_by_depth"].items():
                dom_trajs_depth[d] += cnt
            for d, cnt in plan["expanded_by_depth"].items():
                dom_exp_depth[d] += cnt
            dom_unique += plan["unique_canonical_graphs"]
            dom_worker += plan["worker_api_calls"]
            dom_agg += plan["aggregator_api_calls"]
            for mname in mandatory:
                if it["task_id"] in val_ids:
                    router_cov_val[mname] += 1
                else:
                    router_cov_train[mname] += 1

        report["domains"][bname] = {
            "train_tasks": len(tr_items),
            "val_tasks": len(va_items),
            "tree_trajs_by_depth": dict(sorted(dom_trajs_depth.items())),
            "expanded_prefixes_by_depth": dict(sorted(dom_exp_depth.items())),
            "total_unique_canonical_graphs": dom_unique,
            "avg_unique_graphs_per_task": round(dom_unique / len(items), 2),
            "worker_api_calls": dom_worker,
            "aggregator_api_calls": dom_agg,
            "total_api_calls": dom_worker + dom_agg,
            "router_coverage_train": {k: f"{v}/{len(tr_items)}" for k, v in router_cov_train.items()},
            "router_coverage_val": {k: f"{v}/{len(va_items)}" for k, v in router_cov_val.items()},
        }
        grand_unique += dom_unique
        grand_worker += dom_worker
        grand_agg += dom_agg

    report["grand_total"] = {
        "total_tasks": 80,
        "total_unique_canonical_graphs": grand_unique,
        "worker_api_calls": grand_worker,
        "aggregator_api_calls": grand_agg,
        "total_api_calls": grand_worker + grand_agg,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-API Dry-Run Collector Budget Report")
    parser.add_argument("--dry_run", action="store_true", default=True)
    parser.add_argument("--schedule", type=int, nargs="+", default=[2, 2, 2, 1, 1])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    gd_root = repo_root.parent / "GDesigner"
    rep = run_dry_run_report(gd_root, branch_schedule=tuple(args.schedule))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
