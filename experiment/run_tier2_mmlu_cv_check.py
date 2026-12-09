"""Zero-API 5-Fold CV + Sampled Node Count Diagnostic on 60-Task Merged MMLU-Pro Pool."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer
from experiment.run_tier1_5fold_cv import make_model_factory
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, run_5fold_cv_select, train_dag_dpo
from experiment.utils import generate_graph


def main() -> None:
    t0 = time.time()
    b = "mmlu_pro"
    orig_dir = REPO_ROOT / f"results/pilot_dag_dpo_{b}"
    strong_dir = REPO_ROOT / "results/tier2_mmlu_pro_strong"

    orig_pool = torch.load(orig_dir / "cold_start_pool.pt", map_location="cpu", weights_only=False)
    synth_pool = torch.load(strong_dir / "synth_cold_start_pool.pt", map_location="cpu", weights_only=False)
    merged_raw = {**orig_pool, **synth_pool}

    cands_by_task = {
        tid: [c for c in cs if c.graph.number_of_nodes() >= 2]
        for tid, cs in merged_raw.items()
    }

    cfg = get_domain_config(b)
    role_names = list(cfg["roles_dict"].keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    factory = make_model_factory(b, orig_dir, role_to_id, id_to_role, min_nodes=2)

    grid = [
        {"beta": 0.15, "lr_dpo": 5e-5, "lam_pop": 0.5},
        {"beta": 0.15, "lr_dpo": 1e-4, "lam_pop": 0.5},
        {"beta": 0.25, "lr_dpo": 5e-5, "lam_pop": 0.5},
    ]

    cv = run_5fold_cv_select(
        cands_by_task,
        model_factory=factory,
        hparam_grid=grid,
        eval_epochs=(5, 10, 15),
        n_folds=5,
        lam=0.05,
        lexicographic=True,
        dag_aug_perms=3,
        sft_epochs=25,
        seed=42,
    )
    best = cv["best"]
    print(f"[5-Fold CV Best ({time.time()-t0:.1f}s)] {json.dumps(best)}", flush=True)

    # Train final model on 60-task merged pool & check sampled graph node count on 160 test queries (0 API)
    pos_cands, pref_pairs, _ = build_preference_pairs(
        cands_by_task, lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=3, seed=42
    )
    model = factory()
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        use_graph_dpo=True,
        sft_epochs=25,
        dpo_epochs=int(best["dpo_epochs"]),
        lr_sft=1e-3,
        lr_dpo=float(best["lr_dpo"]),
        beta=float(best["beta"]),
        alpha_dpo=1.0,
        lam_pop=float(best["lam_pop"]),
        batch_size=8,
        seed=42,
        verbose=False,
    )
    model.eval()

    ds, _ = load_benchmark(b)
    eval_data = ds[TRAIN_SPLIT_SIZE:]
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    nodes, edges = [], []
    with torch.no_grad():
        for i, rec in enumerate(eval_data):
            tt = format_task(b, rec)
            emb = torch.tensor(sm.encode(tt), device="cpu").float()
            gs = generate_graph(model, emb, cfg["roles_dict"], f"chk_{i}")
            if gs and gs[0].number_of_nodes() > 0:
                nodes.append(gs[0].number_of_nodes())
                edges.append(gs[0].number_of_edges())

    out = {
        "cv_best": best,
        "sampled_avg_nodes": round(float(np.mean(nodes)), 3),
        "sampled_avg_edges": round(float(np.mean(edges)), 3),
        "node_dist": {str(k): int(nodes.count(k)) for k in sorted(set(nodes))},
    }
    (strong_dir / "cv_check_norm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Sampled 160 Test Queries (0 API)] {json.dumps(out)}", flush=True)


if __name__ == "__main__":
    main()
