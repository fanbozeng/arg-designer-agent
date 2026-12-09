"""Run local pure30 DPO-signal ablations without answer-model or remote API calls."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.train_dag_dpo import build_preference_pairs, train_dag_dpo


ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt"
OUT_DIR = ROOT / "results/tier2_mmlu_pro_strong/pure30_signal_ablation"
OUT_PATH = OUT_DIR / "pure30_signal_ablation.json"
ROLE_NAMES = [
    "Knowlegable Expert", "Wiki Searcher", "Critic", "Mathematician",
    "Psychologist", "Historian", "Doctor", "Lawyer", "Economist",
    "Programmer", "Fake",
]
SEED = 42


def make_model(data_dir: Path, role_to_id: dict[str, int], id_to_role: dict[int, str], stats: dict[str, int]):
    args = Args().update_args()
    args.device = "cpu"
    args.dataset = "mmlu"
    args.dataset_name = "mmlu"
    args.data_dir = str(data_dir)
    args.role_mapping = role_to_id
    args.id_to_role = id_to_role
    args.START_TOKEN_ID = len(role_to_id)
    args.END_TOKEN_ID = len(role_to_id) + 1
    args.is_dag = True
    args.max_prev_node = 4
    args.max_head_and_tail = None
    args.use_struct_dec = True
    args.struct_d_model = 64
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    return ARGDesigner(args, stats)


def capture_rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_rng_state(state) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def inspect_validation_topologies(model, val_candidates: dict[str, list[Any]]) -> dict[str, Any]:
    state = capture_rng_state()
    random.seed(4200)
    np.random.seed(4200)
    torch.manual_seed(4200)

    rows = []
    for task_id in sorted(val_candidates):
        candidate = val_candidates[task_id][0]
        with torch.no_grad():
            graph = model.sample(
                num_samples=1,
                batch_size=1,
                task_embedding=candidate.task_embedding,
                question_id=task_id,
                vis=False,
            )[0]
        rows.append({
            "task_id": task_id,
            "nodes": graph.number_of_nodes(),
            "roles": graph.graph.get("roles", []),
            "third_node_decision": graph.graph.get("third_node_decision"),
        })

    restore_rng_state(state)
    node_counts = {str(n): sum(row["nodes"] == n for row in rows) for n in (2, 3, 4, 5)}
    stop_probs = [row["third_node_decision"]["p_stop"] for row in rows]
    return {
        "n_tasks": len(rows),
        "p_stop_mean": float(np.mean(stop_probs)),
        "p_stop_median": float(np.median(stop_probs)),
        "node_count_distribution": node_counts,
        "average_nodes": float(np.mean([row["nodes"] for row in rows])),
        "per_task": rows,
    }


def serialize_pair_stats(pairs) -> dict[str, Any]:
    result = {}
    for pair_type in ("correctness", "parsimony"):
        subset = [pair for pair in pairs if pair.pair_type == pair_type]
        result[pair_type] = {
            "count": len(subset),
            "weight_sum": float(sum(pair.weight for pair in subset)),
            "positive_nodes": {
                str(nodes): sum(pair.pos_graph.number_of_nodes() == nodes for pair in subset)
                for nodes in (2, 3, 4)
            },
        }
    return result


def run_condition(name, description, positive_graphs, pairs, val_pairs, val_candidates, data_dir,
                  role_to_id, id_to_role, stats, use_graph_dpo=True):
    model = make_model(data_dir, role_to_id, id_to_role, stats)
    stages: dict[str, Any] = {}

    def inspect_stage(stage_model):
        stages["warm_start"] = inspect_validation_topologies(stage_model, val_candidates)

    def inspect_epoch(epoch_model, epoch, train_metrics, val_metrics):
        stages.setdefault("epochs", []).append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "topology": inspect_validation_topologies(epoch_model, val_candidates),
        })

    train_stats = train_dag_dpo(
        model,
        positive_graphs,
        pairs,
        use_graph_dpo=use_graph_dpo,
        sft_epochs=5,
        dpo_epochs=10,
        lr_sft=3e-4,
        lr_dpo=5e-5,
        beta=0.15,
        alpha_dpo=1.0,
        alpha_mle=0.1,
        lam_pop=0.5,
        batch_size=8,
        seed=SEED,
        verbose=True,
        val_pairs=val_pairs if use_graph_dpo else None,
        on_sft_complete=inspect_stage,
        on_epoch_complete=inspect_epoch if use_graph_dpo else None,
    )

    if not use_graph_dpo:
        stages["final"] = stages["warm_start"]
    else:
        stages["final"] = inspect_validation_topologies(model, val_candidates)

    checkpoint = OUT_DIR / f"{name}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(model.args),
        "data_statistics": stats,
        "role_mapping": role_to_id,
        "id_to_role": id_to_role,
        "train_stats": train_stats,
    }, checkpoint)
    return {
        "description": description,
        "positive_graph_examples": len(positive_graphs),
        "training_pairs": len(pairs),
        "validation_pairs": len(val_pairs),
        "pair_stats": serialize_pair_stats(pairs),
        "stages": stages,
        "train_stats": train_stats,
        "checkpoint": str(checkpoint),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = torch.load(POOL_PATH, map_location="cpu", weights_only=False)
    candidates = {
        task_id: [candidate for candidate in values if candidate.graph.number_of_nodes() >= 2]
        for task_id, values in pool.items()
    }
    task_ids = sorted(candidates)
    random.Random(SEED).shuffle(task_ids)
    val_ids = set(task_ids[:6])
    train_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id not in val_ids}
    val_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id in val_ids}

    positive_graphs, all_pairs, c_ref = build_preference_pairs(
        train_candidates, lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1,
        dag_aug_perms=3, seed=SEED,
    )
    _, val_pairs, _ = build_preference_pairs(
        val_candidates, lam=0.05, c_ref=c_ref, lexicographic=True,
        w_main=1.0, w_aux=0.1, dag_aug_perms=1, seed=SEED,
    )
    main_pairs = [pair for pair in all_pairs if pair.pair_type == "correctness"]
    no_aux_pairs = main_pairs
    no_aux_val_pairs = [pair for pair in val_pairs if pair.pair_type == "correctness"]
    half_aux_pairs = [
        pair if pair.pair_type == "correctness" else pair.__class__(
            task_id=pair.task_id,
            pos_graph=pair.pos_graph,
            neg_graph=pair.neg_graph,
            task_embedding=pair.task_embedding,
            weight=pair.weight * 0.5,
            utility_gap=pair.utility_gap,
            pair_type=pair.pair_type,
        )
        for pair in all_pairs
    ]
    _, half_aux_val_pairs, _ = build_preference_pairs(
        val_candidates, lam=0.05, c_ref=c_ref, lexicographic=True,
        w_main=1.0, w_aux=0.05, dag_aug_perms=1, seed=SEED,
    )

    role_to_id = {role: index for index, role in enumerate(ROLE_NAMES)}
    id_to_role = {index: role for role, index in role_to_id.items()}
    stats = {
        "max_num_nodes": 5,
        "min_num_nodes": 2,
        "num_node_labels": len(role_to_id) + 2,
        "num_edge_labels": 1,
        "agent_nums": 4,
    }
    data_dir = ROOT / "results/pilot_dag_dpo_mmlu_pro"

    base = {
        "api_calls": 0,
        "dataset": str(POOL_PATH),
        "train_tasks": len(train_candidates),
        "validation_tasks": sorted(val_ids),
        "split_seed": SEED,
        "c_ref": c_ref,
        "training_config": {
            "sft_epochs": 5,
            "lr_sft": 3e-4,
            "dpo_epochs": 10,
            "lr_dpo": 5e-5,
            "beta": 0.15,
            "lam_pop": 0.5,
            "alpha_dpo": 1.0,
            "alpha_mle": 0.1,
            "batch_size": 8,
            "seed": SEED,
            "w_main": 1.0,
            "w_aux": 0.1,
        },
        "conditions": {},
    }
    conditions = [
        ("current_control", "SFT + all Pass/Fail and Pass/Pass pairs at w_aux=0.1", all_pairs, val_pairs, True),
        ("warm_start_only", "SFT only, no DPO", [], [], False),
        ("no_parsimony_aux", "SFT + Pass/Fail pairs only", no_aux_pairs, no_aux_val_pairs, True),
        ("half_parsimony_aux", "SFT + all pairs with Pass/Pass weight halved", half_aux_pairs, half_aux_val_pairs, True),
    ]

    for name, description, pairs, condition_val_pairs, use_graph_dpo in conditions:
        print(f"\n=== {name}: {description} ===", flush=True)
        base["conditions"][name] = run_condition(
            name, description, positive_graphs, pairs, condition_val_pairs,
            val_candidates, data_dir, role_to_id, id_to_role, stats, use_graph_dpo,
        )
        OUT_PATH.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved partial results to {OUT_PATH}", flush=True)

    print(json.dumps(base, ensure_ascii=False, indent=2))
    print(f"Saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
