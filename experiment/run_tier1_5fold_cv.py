"""Stage A1 (Zero-API): 5-Domain 5-Fold Cross-Validation Diagnostic for DAG-DPO-ARG v2 (Tier 1).

Strictly operates on the 30-task cached `cold_start_pool.pt` per domain (0 cloud API calls,
0 test-set access). Compares:
  - v1 (EXP-07 recipe): non-lexicographic, lam_pop=0.0, dag_aug_perms=1, beta=0.15, lr=1e-4, ep=15
  - v2 (Tier 1 recipe): lexicographic 1.0/0.1 weighting + DPOP + DAG topological-order augmentation
                        + 5-fold CV over (beta, lr_dpo, lam_pop, dpo_epochs)

Saves optimal per-domain hyperparameters and displacement diagnostics to:
  results/tier1_cv/best_hparams_5domain.json
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.train_dag_dpo import build_preference_pairs, run_5fold_cv_select

BENCHES = ["humaneval_plus", "mbpp_plus", "hotpotqa", "aqua", "mmlu_pro"]


def make_model_factory(benchmark: str, work_dir: Path, role_to_id: Dict[str, int], id_to_role: Dict[int, str], min_nodes: int = 2):
    cfg = get_domain_config(benchmark)

    def _factory() -> ARGDesigner:
        a = Args().update_args()
        a.device = "cpu"
        a.dataset = cfg["arg_dataset"]
        a.dataset_name = cfg["arg_dataset"]
        a.data_dir = str(work_dir)
        a.role_mapping = role_to_id
        a.id_to_role = id_to_role
        a.START_TOKEN_ID = len(role_to_id)
        a.END_TOKEN_ID = len(role_to_id) + 1
        a.is_dag = True
        a.max_prev_node = 4
        a.max_head_and_tail = None
        a.use_struct_dec = True
        a.struct_d_model = 64
        stats = {
            "max_num_nodes": 5,
            "min_num_nodes": min_nodes,
            "num_node_labels": len(role_to_id) + 2,
            "num_edge_labels": 1,
            "agent_nums": 4,
        }
        return ARGDesigner(a, stats)

    return _factory


def main() -> None:
    t_all = time.time()
    out_dir = REPO_ROOT / "results/tier1_cv"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Focused 4-config grid x 4 early-stop checkpoints = 16 candidates per domain (5-fold CV, ~1.5 min/domain)
    v2_grid = [
        {"beta": 0.10, "lr_dpo": 1e-4, "lam_pop": 0.3},
        {"beta": 0.15, "lr_dpo": 1e-4, "lam_pop": 0.3},
        {"beta": 0.15, "lr_dpo": 1e-4, "lam_pop": 0.5},
        {"beta": 0.25, "lr_dpo": 1e-4, "lam_pop": 0.3},
    ]
    v1_grid = [{"beta": 0.15, "lr_dpo": 1e-4, "lam_pop": 0.0}]

    out_path = out_dir / "best_hparams_5domain.json"
    summary: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"benchmarks": {}}

    for b in BENCHES:
        t0 = time.time()
        work_dir = REPO_ROOT / f"results/pilot_dag_dpo_{b}"
        pool_path = work_dir / "cold_start_pool.pt"
        emb_pkl = work_dir / "precomputed_role_embeddings.pkl"
        assert pool_path.exists(), f"Missing cached pool: {pool_path}"
        assert emb_pkl.exists(), f"Missing precomputed role embs: {emb_pkl}"

        cands_raw = torch.load(pool_path, map_location="cpu", weights_only=False)
        # Filter strictly to min_nodes >= 2 (matching EXP-07)
        cands_by_task = {
            tid: [c for c in cs if c.graph.number_of_nodes() >= 2]
            for tid, cs in cands_raw.items()
        }

        cfg = get_domain_config(b)
        role_names = list(cfg["roles_dict"].keys())
        role_to_id = {r: i for i, r in enumerate(role_names)}
        id_to_role = {i: r for i, r in enumerate(role_names)}
        factory = make_model_factory(b, work_dir, role_to_id, id_to_role, min_nodes=2)

        # Pair stats comparison (v1 vs v2)
        pos_v1, pairs_v1, _ = build_preference_pairs(cands_by_task, lam=0.05, lexicographic=False, dag_aug_perms=1)
        pos_v2, pairs_v2, _ = build_preference_pairs(cands_by_task, lam=0.05, lexicographic=True, dag_aug_perms=3)

        # 5-fold CV for v1 (EXP-07 default at ep=15)
        cv_v1 = run_5fold_cv_select(
            cands_by_task,
            model_factory=factory,
            hparam_grid=v1_grid,
            eval_epochs=(15,),
            n_folds=5,
            lam=0.05,
            lexicographic=False,
            dag_aug_perms=1,
            sft_epochs=20,
            seed=42,
        )

        # 5-fold CV for v2 (Tier 1)
        cv_v2 = run_5fold_cv_select(
            cands_by_task,
            model_factory=factory,
            hparam_grid=v2_grid,
            eval_epochs=(5, 10, 15, 20),
            n_folds=5,
            lam=0.05,
            lexicographic=True,
            dag_aug_perms=3,
            sft_epochs=20,
            seed=42,
        )

        b1, b2 = cv_v1["best"], cv_v2["best"]
        summary["benchmarks"][b] = {
            "v1_counts": {
                "pos": len(pos_v1),
                "pairs": len(pairs_v1),
                "corr": sum(1 for p in pairs_v1 if p.pair_type == "correctness"),
                "pars": sum(1 for p in pairs_v1 if p.pair_type == "parsimony"),
            },
            "v2_counts": {
                "pos": len(pos_v2),
                "pairs": len(pairs_v2),
                "corr": sum(1 for p in pairs_v2 if p.pair_type == "correctness"),
                "pars": sum(1 for p in pairs_v2 if p.pair_type == "parsimony"),
            },
            "v1_cv": b1,
            "v2_cv_best": b2,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[{b:14s}] ({time.time()-t0:4.1f}s) | "
            f"v1: pair_acc={b1.get('val_pair_acc',0)*100:5.1f}%, main_acc={b1.get('val_main_acc',0)*100:5.1f}%, chosen_d={b1.get('val_chosen_delta',0):+.3f} | "
            f"v2: pair_acc={b2.get('val_pair_acc',0)*100:5.1f}%, main_acc={b2.get('val_main_acc',0)*100:5.1f}%, chosen_d={b2.get('val_chosen_delta',0):+.3f} | "
            f"best=(beta={b2.get('beta')}, lr={b2.get('lr_dpo')}, pop={b2.get('lam_pop')}, ep={b2.get('dpo_epochs')})",
            flush=True,
        )
        # Incremental save after each domain so progress is never lost
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Macro comparison
    v1_mains = [summary["benchmarks"][b]["v1_cv"]["val_main_acc"] for b in BENCHES]
    v2_mains = [summary["benchmarks"][b]["v2_cv_best"]["val_main_acc"] for b in BENCHES]
    v1_pairs = [summary["benchmarks"][b]["v1_cv"]["val_pair_acc"] for b in BENCHES]
    v2_pairs = [summary["benchmarks"][b]["v2_cv_best"]["val_pair_acc"] for b in BENCHES]
    v1_cd = [summary["benchmarks"][b]["v1_cv"]["val_chosen_delta"] for b in BENCHES]
    v2_cd = [summary["benchmarks"][b]["v2_cv_best"]["val_chosen_delta"] for b in BENCHES]

    summary["macro"] = {
        "v1_val_main_acc": round(float(np.mean(v1_mains)), 4),
        "v2_val_main_acc": round(float(np.mean(v2_mains)), 4),
        "v1_val_pair_acc": round(float(np.mean(v1_pairs)), 4),
        "v2_val_pair_acc": round(float(np.mean(v2_pairs)), 4),
        "v1_val_chosen_delta": round(float(np.mean(v1_cd)), 4),
        "v2_val_chosen_delta": round(float(np.mean(v2_cd)), 4),
        "total_elapsed_s": round(time.time() - t_all, 1),
    }

    out_path = out_dir / "best_hparams_5domain.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== 5-DOMAIN MACRO 5-FOLD CV SUMMARY (0 API CALLS) ===", flush=True)
    print(json.dumps(summary["macro"], indent=2), flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
