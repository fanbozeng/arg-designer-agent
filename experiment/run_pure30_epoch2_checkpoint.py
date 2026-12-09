"""Train the approved pure30 two-epoch checkpoint using only local cached data."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.run_pure30_aux_loss_factorial import (
    ROLE_NAMES,
    inspect_validation_topologies,
    make_matched_batches,
    make_model,
)
from experiment.train_dag_dpo import build_preference_pairs, train_dag_dpo


ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt"
OUT_DIR = ROOT / "results/tier2_mmlu_pro_strong"
CHECKPOINT_PATH = OUT_DIR / "pure30_epoch2_checkpoint.pt"
REPORT_PATH = OUT_DIR / "pure30_epoch2_training.json"
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = torch.load(POOL_PATH, map_location="cpu", weights_only=False)
    candidates = {
        task_id: [candidate for candidate in values if candidate.graph.number_of_nodes() >= 2]
        for task_id, values in pool.items()
    }
    task_ids = sorted(candidates)
    random.Random(42).shuffle(task_ids)
    val_ids = set(task_ids[:6])
    train_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id not in val_ids}
    val_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id in val_ids}

    positive_graphs, pairs, c_ref = build_preference_pairs(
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
    data_statistics = {
        "max_num_nodes": 5,
        "min_num_nodes": 2,
        "num_node_labels": len(role_to_id) + 2,
        "num_edge_labels": 1,
        "agent_nums": 4,
    }
    data_dir = ROOT / "results/pilot_dag_dpo_mmlu_pro"
    model = make_model(SEED, data_dir, role_to_id, id_to_role, data_statistics)
    stage_records: dict[str, Any] = {}

    def inspect_warm_start(stage_model) -> None:
        stage_records["warm_start"] = inspect_validation_topologies(
            stage_model, val_candidates, SEED
        )

    def inspect_epoch(stage_model, epoch, train_metrics, val_metrics) -> None:
        stage_records.setdefault("epochs", []).append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "topology": inspect_validation_topologies(stage_model, val_candidates, SEED),
        })

    train_stats = train_dag_dpo(
        model,
        positive_graphs,
        pairs,
        use_graph_dpo=True,
        sft_epochs=5,
        dpo_epochs=2,
        lr_sft=3e-4,
        lr_dpo=5e-5,
        beta=0.15,
        alpha_dpo=1.0,
        alpha_mle=0.1,
        lam_pop=0.5,
        batch_size=8,
        seed=SEED,
        verbose=True,
        val_pairs=val_pairs,
        on_sft_complete=inspect_warm_start,
        on_epoch_complete=inspect_epoch,
        pair_batch_sampler=make_matched_batches,
    )
    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(model.args),
        "data_statistics": data_statistics,
        "role_mapping": role_to_id,
        "id_to_role": id_to_role,
        "train_stats": train_stats,
        "seed": SEED,
        "condition": "all_losses",
        "dpo_epochs": 2,
    }, CHECKPOINT_PATH)

    report = {
        "api_calls": 0,
        "checkpoint": str(CHECKPOINT_PATH),
        "pool_path": str(POOL_PATH),
        "pool_sha256": sha256(POOL_PATH),
        "seed": SEED,
        "training_tasks": sorted(train_candidates),
        "validation_tasks": sorted(val_candidates),
        "positive_graphs": len(positive_graphs),
        "training_pairs": len(pairs),
        "pair_weight_sum": {
            kind: float(sum(pair.weight for pair in pairs if pair.pair_type == kind))
            for kind in ("correctness", "parsimony")
        },
        "training_config": {
            "sft_epochs": 5,
            "dpo_epochs": 2,
            "lr_sft": 3e-4,
            "lr_dpo": 5e-5,
            "beta": 0.15,
            "lam_pop": 0.5,
            "alpha_dpo": 1.0,
            "alpha_mle": 0.1,
            "batch_size": 8,
            "batching": "EXP-12 matched stratified batches",
        },
        "code_sha256": {
            "runner": sha256(Path(__file__)),
            "trainer": sha256(Path(__file__).with_name("train_dag_dpo.py")),
        },
        "train_stats": train_stats,
        "stages": stage_records,
        "final_topology": inspect_validation_topologies(model, val_candidates, SEED),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "api_calls": 0,
        "checkpoint": str(CHECKPOINT_PATH),
        "training_pairs": len(pairs),
        "epoch2_topology": stage_records["epochs"][-1]["topology"],
        "epoch2_validation": stage_records["epochs"][-1]["validation"],
        "report": str(REPORT_PATH),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
