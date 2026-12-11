"""EXP-25 (0 API): Hyperparameter sensitivity (beta, lam_pop) + Case Study extraction.

Uses cached enriched_pool.pt for HumanEval+ and MMLU-Pro with 0 API calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


def run_sweep(benchmark: str) -> Dict[str, Any]:
    cfg = get_domain_config(benchmark)
    data_dir = REPO_ROOT / f"results/pilot_dag_dpo_{benchmark}"
    pool = torch.load(REPO_ROOT / f"results/exp18_{benchmark}/enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)
    args_obj, data_stats = build_domain_args(benchmark, data_dir, cfg["roles_dict"])

    beta_rows = []
    for beta in (0.05, 0.10, 0.15, 0.25, 0.40):
        set_random_seed(42)
        m = make_model(args_obj, data_stats)
        train_dag_dpo(m, pos_cands, pref_pairs, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=beta, lam_pop=0.05, seed=42)
        m.eval()
        nodes = [m.sample(num_samples=1, batch_size=1, task_embedding=c[0].task_embedding, no_repeat_roles=True)[0].number_of_nodes() for c in pool.values()]
        beta_rows.append({"beta": beta, "avg_nodes": float(np.mean(nodes)), "max_nodes": int(np.max(nodes))})
        print(f"[EXP-25 {benchmark}] beta={beta}: avg_nodes={np.mean(nodes):.2f}", flush=True)

    lam_rows = []
    for lam in (0.0, 0.02, 0.05, 0.10, 0.25):
        set_random_seed(42)
        m = make_model(args_obj, data_stats)
        train_dag_dpo(m, pos_cands, pref_pairs, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15, lam_pop=lam, seed=42)
        m.eval()
        nodes = [m.sample(num_samples=1, batch_size=1, task_embedding=c[0].task_embedding, no_repeat_roles=True)[0].number_of_nodes() for c in pool.values()]
        lam_rows.append({"lam_pop": lam, "avg_nodes": float(np.mean(nodes)), "max_nodes": int(np.max(nodes))})
        print(f"[EXP-25 {benchmark}] lam_pop={lam}: avg_nodes={np.mean(nodes):.2f}", flush=True)

    return {"beta_sweep": beta_rows, "lam_pop_sweep": lam_rows}


def main() -> None:
    out_dir = REPO_ROOT / "results/exp25_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {b: run_sweep(b) for b in ("humaneval_plus", "mmlu_pro")}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-25] 0-API SENSITIVITY COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
