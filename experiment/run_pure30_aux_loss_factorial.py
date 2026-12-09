"""Factorial ablation of auxiliary-pair DPO and MLE losses on cached pure30 data."""
from __future__ import annotations

import hashlib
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
OUT_DIR = ROOT / "results/tier2_mmlu_pro_strong/pure30_aux_loss_factorial"
OUT_PATH = OUT_DIR / "pure30_aux_loss_factorial.json"
SEEDS = (42, 43, 44)
TOPOLOGY_REPEATS = 5
ROLE_NAMES = [
    "Knowlegable Expert", "Wiki Searcher", "Critic", "Mathematician",
    "Psychologist", "Historian", "Doctor", "Lawyer", "Economist",
    "Programmer", "Fake",
]
CONDITIONS = {
    "all_losses": {"dpo_pair_types": None, "mle_pair_types": None},
    "no_aux_dpo": {"dpo_pair_types": {"correctness"}, "mle_pair_types": None},
    "no_aux_mle": {"dpo_pair_types": None, "mle_pair_types": {"correctness"}},
    "no_aux_losses": {"dpo_pair_types": {"correctness"}, "mle_pair_types": {"correctness"}},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_model(seed: int, data_dir: Path, role_to_id: dict[str, int],
               id_to_role: dict[int, str], stats: dict[str, int]):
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return ARGDesigner(args, stats)


def capture_rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_rng_state(state) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def make_matched_batches(pairs, epoch: int, seed: int):
    rng = random.Random(seed * 10_000 + epoch)
    groups = {
        pair_type: [pair for pair in pairs if pair.pair_type == pair_type]
        for pair_type in ("correctness", "parsimony")
    }
    for group in groups.values():
        rng.shuffle(group)

    batch_count = (len(pairs) + 7) // 8
    batches = [[] for _ in range(batch_count)]
    for pair_type in ("correctness", "parsimony"):
        for pair in groups[pair_type]:
            next_batch = min(range(batch_count), key=lambda index: (len(batches[index]), index))
            batches[next_batch].append(pair)

    for batch in batches:
        rng.shuffle(batch)
    rng.shuffle(batches)
    return batches


def inspect_validation_topologies(model, val_candidates: dict[str, list[Any]], seed: int) -> dict[str, Any]:
    state = capture_rng_state()
    rows = []
    for repeat in range(TOPOLOGY_REPEATS):
        sample_seed = seed * 100_000 + 4200 + repeat
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        torch.manual_seed(sample_seed)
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
                "repeat": repeat,
                "nodes": graph.number_of_nodes(),
                "roles": graph.graph.get("roles", []),
                "third_node_decision": graph.graph.get("third_node_decision"),
            })
    restore_rng_state(state)

    node_counts = {str(n): sum(row["nodes"] == n for row in rows) for n in (2, 3, 4, 5)}
    stop_probs = [row["third_node_decision"]["p_stop"] for row in rows]
    role_counts: dict[str, int] = {}
    for row in rows:
        for role in row["roles"]:
            role_counts[role] = role_counts.get(role, 0) + 1
    return {
        "n_samples": len(rows),
        "n_tasks": len(val_candidates),
        "repeats_per_task": TOPOLOGY_REPEATS,
        "p_stop_mean": float(np.mean(stop_probs)),
        "p_stop_median": float(np.median(stop_probs)),
        "node_count_distribution": node_counts,
        "average_nodes": float(np.mean([row["nodes"] for row in rows])),
        "role_counts": role_counts,
        "per_task_repeat": rows,
    }


def run_one(seed: int, condition: str, loss_config: dict[str, Any], positive_graphs,
            pairs, val_pairs, val_candidates, c_ref, data_dir, role_to_id, id_to_role, stats):
    model = make_model(seed, data_dir, role_to_id, id_to_role, stats)
    stages: dict[str, Any] = {}

    def inspect_warm_start(stage_model):
        stages["warm_start"] = inspect_validation_topologies(stage_model, val_candidates, seed)

    def inspect_epoch(epoch_model, epoch, train_metrics, val_metrics):
        stages.setdefault("epochs", []).append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "topology": inspect_validation_topologies(epoch_model, val_candidates, seed),
        })

    train_stats = train_dag_dpo(
        model,
        positive_graphs,
        pairs,
        use_graph_dpo=True,
        sft_epochs=5,
        dpo_epochs=10,
        lr_sft=3e-4,
        lr_dpo=5e-5,
        beta=0.15,
        alpha_dpo=1.0,
        alpha_mle=0.1,
        lam_pop=0.5,
        batch_size=8,
        seed=seed,
        verbose=True,
        val_pairs=val_pairs,
        on_sft_complete=inspect_warm_start,
        on_epoch_complete=inspect_epoch,
        pair_batch_sampler=make_matched_batches,
        **loss_config,
    )
    checkpoint_path = OUT_DIR / f"{condition}_seed{seed}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(model.args),
        "data_statistics": stats,
        "role_mapping": role_to_id,
        "id_to_role": id_to_role,
        "train_stats": train_stats,
        "seed": seed,
        "condition": condition,
        "loss_config": {
            key: sorted(value) if value is not None else None
            for key, value in loss_config.items()
        },
    }, checkpoint_path)
    return {
        "seed": seed,
        "loss_config": {
            key: sorted(value) if value is not None else "all"
            for key, value in loss_config.items()
        },
        "training_pairs": len(pairs),
        "train_stats": train_stats,
        "stages": stages,
        "final": inspect_validation_topologies(model, val_candidates, seed),
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = torch.load(POOL_PATH, map_location="cpu", weights_only=False)
    candidates = {
        task_id: [candidate for candidate in values if candidate.graph.number_of_nodes() >= 2]
        for task_id, values in pool.items()
    }
    shuffled_ids = sorted(candidates)
    random.Random(42).shuffle(shuffled_ids)
    val_ids = set(shuffled_ids[:6])
    train_candidates = {task_id: candidates[task_id] for task_id in shuffled_ids if task_id not in val_ids}
    val_candidates = {task_id: candidates[task_id] for task_id in shuffled_ids if task_id in val_ids}

    positive_graphs, all_pairs, c_ref = build_preference_pairs(
        train_candidates,
        lam=0.05,
        lexicographic=True,
        w_main=1.0,
        w_aux=0.1,
        dag_aug_perms=3,
        seed=42,
    )
    _, val_pairs, _ = build_preference_pairs(
        val_candidates,
        lam=0.05,
        c_ref=c_ref,
        lexicographic=True,
        w_main=1.0,
        w_aux=0.1,
        dag_aug_perms=1,
        seed=42,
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
    report: dict[str, Any] = {
        "api_calls": 0,
        "pool_path": str(POOL_PATH),
        "pool_sha256": sha256(POOL_PATH),
        "task_split_seed": 42,
        "training_tasks": sorted(train_candidates),
        "validation_tasks": sorted(val_candidates),
        "positive_graphs": len(positive_graphs),
        "training_pairs": len(all_pairs),
        "pair_weight_sum": {
            kind: float(sum(pair.weight for pair in all_pairs if pair.pair_type == kind))
            for kind in ("correctness", "parsimony")
        },
        "c_ref": c_ref,
        "seeds": list(SEEDS),
        "topology_repeats_per_task": TOPOLOGY_REPEATS,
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
            "batching": "每个 epoch 在主轨/辅轨内分别打乱，再按 batch 当前大小贪心分配，四种损失设置共用相同分层批次",
        },
        "code_sha256": {
            "runner": sha256(Path(__file__)),
            "trainer": sha256(Path(__file__).with_name("train_dag_dpo.py")),
        },
        "conditions": {name: {} for name in CONDITIONS},
    }
    for condition, loss_config in CONDITIONS.items():
        for seed in SEEDS:
            print(f"\n=== {condition}, seed={seed} ===", flush=True)
            report["conditions"][condition][str(seed)] = run_one(
                seed,
                condition,
                loss_config,
                positive_graphs,
                all_pairs,
                val_pairs,
                val_candidates,
                c_ref,
                data_dir,
                role_to_id,
                id_to_role,
                stats,
            )
            OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved partial results to {OUT_PATH}", flush=True)

    print(f"Saved factorial results to {OUT_PATH}")


if __name__ == "__main__":
    main()
