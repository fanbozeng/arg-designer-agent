"""Compare local MLE and warm-start fixes without calling an answer model."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.train_dag_dpo import build_preference_pairs, train_dag_dpo
from experiment.utils import generate_graph

TRAIN_SPLIT_SIZE = 40
LETTERS = "ABCDEFGHIJ"
ROLE_NAMES = [
    "Knowlegable Expert", "Wiki Searcher", "Critic", "Mathematician",
    "Psychologist", "Historian", "Doctor", "Lawyer", "Economist",
    "Programmer", "Fake",
]


def format_task(record: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}) {option}" for i, option in enumerate(record["options"]))
    return (
        f"Category: {record.get('category', 'general')}\n"
        f"Question: {record['question']}\n\nOptions:\n{options}\n\n"
        "Reason step by step and end your final line with: The answer is X (where X is a single letter A-J)."
    )


def inspect_policy(model, eval_rows, encoder, role_names, seed):
    torch.manual_seed(seed)
    stop_probabilities = []
    node_counts = []
    rows = []
    for task_id, task_text in eval_rows:
        embedding = torch.tensor(encoder.encode(task_text), dtype=torch.float32)
        graph = generate_graph(model, embedding, {role: "" for role in role_names}, task_id)[0]
        decision = graph.graph.get("third_node_decision")
        if decision is None:
            raise RuntimeError(f"No third-node decision recorded for {task_id}")
        stop_probabilities.append(float(decision["p_stop"]))
        node_counts.append(graph.number_of_nodes())
        rows.append({"task_id": task_id, "nodes": graph.number_of_nodes(), **decision})

    counts = {str(nodes): int(node_counts.count(nodes)) for nodes in (2, 3, 4, 5)}
    return {
        "n_questions": len(rows),
        "p_stop_mean": float(np.mean(stop_probabilities)),
        "p_stop_median": float(np.median(stop_probabilities)),
        "node_count_distribution": counts,
        "node_count_percent": {nodes: count * 100.0 / len(rows) for nodes, count in counts.items()},
        "average_nodes": float(np.mean(node_counts)),
        "per_task": rows,
    }


def make_model(orig_dir, role_to_id, id_to_role, stats):
    args = Args().update_args()
    args.device = "cpu"
    args.dataset = "mmlu"
    args.dataset_name = "mmlu"
    args.data_dir = str(orig_dir)
    args.role_mapping = role_to_id
    args.id_to_role = id_to_role
    args.START_TOKEN_ID = len(role_to_id)
    args.END_TOKEN_ID = len(role_to_id) + 1
    args.is_dag = True
    args.max_prev_node = 4
    args.max_head_and_tail = None
    args.use_struct_dec = True
    args.struct_d_model = 64
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    return ARGDesigner(args, stats), args


def run_pool(pool_name, pool, eval_rows, encoder, out_dir, orig_dir, role_to_id, id_to_role, stats):
    candidates = {
        task_id: [candidate for candidate in values if candidate.graph.number_of_nodes() >= 2]
        for task_id, values in pool.items()
    }
    task_ids = sorted(candidates)
    random.Random(42).shuffle(task_ids)
    n_val = max(1, round(len(task_ids) * 0.2))
    val_ids = set(task_ids[:n_val])
    train_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id not in val_ids}
    val_candidates = {task_id: candidates[task_id] for task_id in task_ids if task_id in val_ids}

    positive_graphs, preference_pairs, c_ref = build_preference_pairs(
        train_candidates, lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1,
        dag_aug_perms=3, seed=42,
    )
    _, val_pairs, _ = build_preference_pairs(
        val_candidates, lam=0.05, c_ref=c_ref, lexicographic=True,
        w_main=1.0, w_aux=0.1, dag_aug_perms=1, seed=42,
    )

    model, args = make_model(orig_dir, role_to_id, id_to_role, stats)
    stages = {}

    def inspect_after_warm_start(current_model):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        stages["warm_start"] = inspect_policy(current_model, eval_rows, encoder, ROLE_NAMES, 4200)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)

    train_stats = train_dag_dpo(
        model,
        positive_graphs,
        preference_pairs,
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
        seed=42,
        verbose=True,
        val_pairs=val_pairs,
        on_sft_complete=inspect_after_warm_start,
    )
    stages["dpo"] = inspect_policy(model, eval_rows, encoder, ROLE_NAMES, 4200)

    pair_weights = {}
    for pair_type in ("correctness", "parsimony"):
        pairs = [pair for pair in preference_pairs if pair.pair_type == pair_type]
        pair_weights[pair_type] = {
            "pair_count": len(pairs),
            "weight_sum": float(sum(pair.weight for pair in pairs)),
            "positive_node_weight_sum": {
                str(nodes): float(sum(pair.weight for pair in pairs if pair.pos_graph.number_of_nodes() == nodes))
                for nodes in (2, 3, 4)
            },
        }

    checkpoint_path = out_dir / f"v2_mlefix_{pool_name}_checkpoint.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(args),
        "data_statistics": stats,
        "role_mapping": role_to_id,
        "id_to_role": id_to_role,
        "train_stats": train_stats,
    }, checkpoint_path)
    return {
        "pool_tasks": len(candidates),
        "train_tasks": len(train_candidates),
        "validation_tasks": len(val_candidates),
        "train_pairs": len(preference_pairs),
        "validation_pairs": len(val_pairs),
        "pair_weights": pair_weights,
        "stage_probabilities": {
            stage: {key: value for key, value in metrics.items() if key != "per_task"}
            for stage, metrics in stages.items()
        },
        "validation_metrics": train_stats.get("val_history", {}).get(10, {}),
        "train_stats": train_stats,
        "per_task": {stage: value["per_task"] for stage, value in stages.items()},
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    out_dir = ROOT / "results/tier2_mmlu_pro_strong"
    orig_dir = ROOT / "results/pilot_dag_dpo_mmlu_pro"
    orig_pool = torch.load(orig_dir / "cold_start_pool.pt", map_location="cpu", weights_only=False)
    synth_pool = torch.load(out_dir / "synth_cold_start_pool.pt", map_location="cpu", weights_only=False)

    role_to_id = {role: index for index, role in enumerate(ROLE_NAMES)}
    id_to_role = {index: role for role, index in role_to_id.items()}
    stats = {
        "max_num_nodes": 5,
        "min_num_nodes": 2,
        "num_node_labels": len(role_to_id) + 2,
        "num_edge_labels": 1,
        "agent_nums": 4,
    }
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    dataset_path = ROOT.parent / "GDesigner/datasets/mmlu_pro/mmlu_pro_200.jsonl"
    dataset = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_rows = []
    for index, record in enumerate(dataset[TRAIN_SPLIT_SIZE:]):
        task_id = str(record.get("task_id", record.get("id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + index}")))
        eval_rows.append((task_id, format_task(record)))

    results = {
        "original30": run_pool(
            "original30", orig_pool, eval_rows, encoder, out_dir, orig_dir, role_to_id, id_to_role, stats
        ),
        "merged60": run_pool(
            "merged60", {**orig_pool, **synth_pool}, eval_rows, encoder, out_dir, orig_dir,
            role_to_id, id_to_role, stats,
        ),
    }
    report = {
        "api_calls": 0,
        "interpretation": "新初始化后用本地缓存训练池复训，评测只生成拓扑，不调用答题模型",
        "validation_split": "固定种子 42 的任务级 80/20 切分，验证题不参与 SFT 或 DPO 更新",
        "training_config": {
            "sft_epochs": 5,
            "lr_sft": 0.0003,
            "dpo_epochs": 10,
            "lr_dpo": 0.00005,
            "alpha_mle": 0.1,
            "alpha_dpo": 1.0,
            "beta": 0.15,
            "lam_pop": 0.5,
        },
        "results": results,
    }
    out_path = out_dir / "mle_warmstart_fix_diagnostic.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved diagnostics to {out_path}")


if __name__ == "__main__":
    main()
