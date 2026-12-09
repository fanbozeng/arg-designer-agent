"""Compare DPO loss normalization on cached pools without calling an API."""
from __future__ import annotations

import copy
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
from mas_framework.prompt.humaneval_prompt_set import ROLE_DESCRIPTION as CODE_ROLES
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/exp15_loss_norm"
OUT_PATH = OUT_DIR / "summary.json"
SEEDS = (42, 43, 44)
BENCHMARKS = ("aqua", "mbpp_plus", "humaneval_plus")
NORMALIZATIONS = ("weight_sum", "batch_size")
SPLIT_SEED = 42
BATCH_SIZE = 8
REPEATS = 15
MAX_NODES = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_model(benchmark: str, data_dir: Path, candidates: dict[str, list[Any]], seed: int) -> ARGDesigner:
    first_candidate = next(candidate for values in candidates.values() for candidate in values)
    role_names = list((CODE_ROLES if benchmark in ("mbpp_plus", "humaneval_plus") else MMLU_ROLES).keys())
    role_to_id = {role: index for index, role in enumerate(role_names)}
    id_to_role = {index: role for role, index in role_to_id.items()}

    args = Args().update_args()
    args.device = "cpu"
    args.dataset = "humaneval" if benchmark in ("mbpp_plus", "humaneval_plus") else "mmlu"
    args.dataset_name = args.dataset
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
    stats = {
        "max_num_nodes": MAX_NODES,
        "min_num_nodes": 2,
        "num_node_labels": len(role_to_id) + 2,
        "num_edge_labels": 1,
        "agent_nums": 4,
    }
    model = ARGDesigner(args, stats)
    if first_candidate.task_embedding.numel() == 0:
        raise ValueError(f"Missing cached task embedding for {benchmark}")
    return model


def split_pool(pool: dict[str, list[Any]]) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    candidates = {
        task_id: [candidate for candidate in values if candidate.graph.number_of_nodes() >= 2]
        for task_id, values in pool.items()
    }
    candidates = {task_id: values for task_id, values in candidates.items() if values}
    task_ids = sorted(candidates)
    random.Random(SPLIT_SEED).shuffle(task_ids)
    val_ids = set(task_ids[: max(1, round(len(task_ids) * 0.2))])
    train = {task_id: candidates[task_id] for task_id in task_ids if task_id not in val_ids}
    val = {task_id: candidates[task_id] for task_id in task_ids if task_id in val_ids}
    return train, val


def make_batches(pairs, epoch: int, seed: int):
    rng = random.Random(seed * 10_000 + epoch)
    groups = {
        kind: [pair for pair in pairs if pair.pair_type == kind]
        for kind in ("correctness", "parsimony")
    }
    for group in groups.values():
        rng.shuffle(group)

    batch_count = (len(pairs) + BATCH_SIZE - 1) // BATCH_SIZE
    batches = [[] for _ in range(batch_count)]
    for kind in ("correctness", "parsimony"):
        for pair in groups[kind]:
            index = min(range(batch_count), key=lambda item: (len(batches[item]), item))
            batches[index].append(pair)
    for batch in batches:
        rng.shuffle(batch)
    rng.shuffle(batches)
    return batches


def inspect_topologies(model: ARGDesigner, val_candidates: dict[str, list[Any]], seed: int) -> dict[str, Any]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    rows = []
    model.eval()
    with torch.no_grad():
        for repeat in range(REPEATS):
            sample_seed = seed * 100_000 + repeat + 15_000
            random.seed(sample_seed)
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)
            for task_id in sorted(val_candidates):
                candidate = val_candidates[task_id][0]
                graph = model.sample(
                    num_samples=1,
                    batch_size=1,
                    task_embedding=candidate.task_embedding,
                    question_id=task_id,
                    vis=False,
                )[0]
                decision = graph.graph.get("third_node_decision") or {}
                rows.append({
                    "task_id": task_id,
                    "repeat": repeat,
                    "nodes": graph.number_of_nodes(),
                    "p_stop_step3": decision.get("p_stop"),
                })
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)

    node_counts = {str(nodes): sum(row["nodes"] == nodes for row in rows) for nodes in range(2, MAX_NODES + 1)}
    stop_rows = [row for row in rows if row["p_stop_step3"] is not None]
    return {
        "n_samples": len(rows),
        "n_validation_tasks": len(val_candidates),
        "repeats_per_task": REPEATS,
        "average_nodes": float(np.mean([row["nodes"] for row in rows])),
        "node_count_distribution": node_counts,
        "stop_at_step3_rate": float(np.mean([row["nodes"] == 2 for row in rows])),
        "p_stop_step3_mean": float(np.mean([row["p_stop_step3"] for row in stop_rows])),
        "p_stop_step3_median": float(np.median([row["p_stop_step3"] for row in stop_rows])),
        "per_task_samples": rows,
    }


def summarize_batches(batch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for kind in ("pure_main", "mixed", "pure_aux"):
        rows = [row for row in batch_rows if row["batch_type"] == kind]
        summary[kind] = {
            "count": len(rows),
            "dpo_loss_mean": float(np.mean([row["dpo_loss"] for row in rows])) if rows else None,
            "mle_loss_mean": float(np.mean([row["mle_loss"] for row in rows])) if rows else None,
            "grad_norm_before_clip_mean": float(np.mean([row["grad_norm_before_clip"] for row in rows])) if rows else None,
            "grad_norm_before_clip_std": float(np.std([row["grad_norm_before_clip"] for row in rows])) if rows else None,
            "mean_weight_sum": float(np.mean([row["weight_sum"] for row in rows])) if rows else None,
        }
    return summary


def run_domain(benchmark: str) -> dict[str, Any]:
    pool_path = ROOT / f"results/pilot_dag_dpo_{benchmark}/cold_start_pool.pt"
    if not pool_path.exists():
        raise FileNotFoundError(f"Cached pool not found: {pool_path}")
    data_dir = pool_path.parent
    pool = torch.load(pool_path, map_location="cpu", weights_only=False)
    train_candidates, val_candidates = split_pool(pool)
    positive_graphs, train_pairs, c_ref = build_preference_pairs(
        train_candidates, lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1,
        dag_aug_perms=3, seed=42,
    )
    _, val_pairs, _ = build_preference_pairs(
        val_candidates, lam=0.05, c_ref=c_ref, lexicographic=True,
        w_main=1.0, w_aux=0.1, dag_aug_perms=1, seed=42,
    )

    domain_result: dict[str, Any] = {
        "pool_path": str(pool_path),
        "pool_sha256": sha256(pool_path),
        "n_tasks": len(pool),
        "train_task_ids": sorted(train_candidates),
        "validation_task_ids": sorted(val_candidates),
        "positive_graphs": len(positive_graphs),
        "training_pairs": len(train_pairs),
        "training_pair_types": {
            kind: sum(pair.pair_type == kind for pair in train_pairs)
            for kind in ("correctness", "parsimony")
        },
        "c_ref": c_ref,
        "seeds": {},
    }
    report["domains"][benchmark] = domain_result
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for seed in SEEDS:
        print(f"\n[{benchmark}] seed={seed}: shared SFT", flush=True)
        model = make_model(benchmark, data_dir, train_candidates, seed)
        train_dag_dpo(
            model,
            positive_graphs,
            train_pairs,
            use_graph_dpo=False,
            sft_epochs=25,
            dpo_epochs=0,
            lr_sft=1e-3,
            batch_size=BATCH_SIZE,
            seed=seed,
            verbose=True,
        )
        shared_sft = copy.deepcopy(model.state_dict())
        seed_result: dict[str, Any] = {"sft_final_topology": inspect_topologies(model, val_candidates, seed), "conditions": {}}

        shared_batches = {epoch: make_batches(train_pairs, epoch, seed) for epoch in range(1, 11)}
        for normalization in NORMALIZATIONS:
            print(f"[{benchmark}] seed={seed}: DPO normalization={normalization}", flush=True)
            dpo_model = make_model(benchmark, data_dir, train_candidates, seed)
            dpo_model.load_state_dict(shared_sft)
            batch_rows: list[dict[str, Any]] = []

            def sampler(_pairs, epoch: int, _seed: int):
                return shared_batches[epoch]

            def on_batch_complete(epoch, step, batch, metrics, grad_norm):
                main_count = sum(pair.pair_type == "correctness" for pair in batch)
                aux_count = sum(pair.pair_type == "parsimony" for pair in batch)
                batch_type = "pure_main" if aux_count == 0 else ("pure_aux" if main_count == 0 else "mixed")
                batch_rows.append({
                    "epoch": epoch,
                    "step": step,
                    "batch_type": batch_type,
                    "main_count": main_count,
                    "aux_count": aux_count,
                    "weight_sum": float(sum(pair.weight for pair in batch)),
                    "dpo_loss": metrics["dpo"],
                    "mle_loss": metrics["mle"],
                    "grad_norm_before_clip": grad_norm,
                })

            train_stats = train_dag_dpo(
                dpo_model,
                positive_graphs,
                train_pairs,
                use_graph_dpo=True,
                sft_epochs=0,
                dpo_epochs=10,
                lr_dpo=5e-5,
                beta=0.15,
                alpha_dpo=1.0,
                alpha_mle=0.1,
                lam_pop=0.5,
                batch_size=BATCH_SIZE,
                seed=seed,
                verbose=True,
                val_pairs=val_pairs,
                eval_checkpoints=(2, 5, 10),
                pair_batch_sampler=sampler,
                loss_normalization=normalization,
                on_batch_complete=on_batch_complete,
            )
            seed_result["conditions"][normalization] = {
                "train_stats": train_stats,
                "batch_summary": summarize_batches(batch_rows),
                "batch_rows": batch_rows,
                "final_topology": inspect_topologies(dpo_model, val_candidates, seed),
            }
        domain_result["seeds"][str(seed)] = seed_result
        OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return domain_result


def main() -> None:
    global report
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "EXP-15 loss normalization control",
        "api_calls": 0,
        "api_policy": "No remote API clients are imported or called by this script.",
        "seeds": list(SEEDS),
        "normalizations": list(NORMALIZATIONS),
        "training_config": {
            "sft_epochs": 25,
            "lr_sft": 1e-3,
            "dpo_epochs": 10,
            "lr_dpo": 5e-5,
            "beta": 0.15,
            "lam_pop": 0.5,
            "alpha_dpo": 1.0,
            "alpha_mle": 0.1,
            "batch_size": BATCH_SIZE,
            "dag_aug_perms": 3,
            "topology_repeats": REPEATS,
        },
        "domains": {},
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for benchmark in BENCHMARKS:
        report["domains"][benchmark] = run_domain(benchmark)
        OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
