"""Stage A2: Evaluate DAG-DPO-ARG v2 (Tier 1) on Held-Out Test Sets using 5-Fold CV Best Hparams.

Reuses cached 30-task `cold_start_pool.pt` (0 cold-start API calls) and evaluates ONLY the
upgraded `Full-v2 (Tier 1)` model on full held-out test tasks, comparing side-by-side with
`EXP-07 (v1 Full)` and `EXP-01 (Official ARG-Designer)`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_pilot_dag_dpo_general import eval_variant, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, train_dag_dpo


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["mmlu_pro", "hotpotqa"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cv_path = REPO_ROOT / "results/tier1_cv/best_hparams_5domain.json"
    cv_data = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else {"benchmarks": {}}
    cv_fallback = {
        "humaneval_plus": {"beta": 0.15, "lr_dpo": 5e-5, "lam_pop": 0.5, "dpo_epochs": 5},
        "mbpp_plus": {"beta": 0.15, "lr_dpo": 5e-5, "lam_pop": 0.5, "dpo_epochs": 5},
        "hotpotqa": {"beta": 0.15, "lr_dpo": 1e-4, "lam_pop": 0.5, "dpo_epochs": 10},
        "aqua": {"beta": 0.15, "lr_dpo": 5e-5, "lam_pop": 0.5, "dpo_epochs": 10},
        "mmlu_pro": {"beta": 0.15, "lr_dpo": 5e-5, "lam_pop": 0.5, "dpo_epochs": 10},
    }
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    out_dir = REPO_ROOT / "results/tier1_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []

    for b in args.benchmarks:
        cfg = get_domain_config(b)
        work_dir = REPO_ROOT / f"results/pilot_dag_dpo_{b}"
        pool_path = work_dir / "cold_start_pool.pt"
        cands_raw = torch.load(pool_path, map_location="cpu", weights_only=False)
        cands_by_task = {
            tid: [c for c in cs if c.graph.number_of_nodes() >= 2]
            for tid, cs in cands_raw.items()
        }

        hp = cv_data.get("benchmarks", {}).get(b, {}).get("v2_cv_best", cv_fallback[b])
        print(f"\n=== [{b}] Training Full-v2 (Tier 1) with CV-best hparams: {hp} ===", flush=True)

        pos_cands, pref_pairs, c_ref = build_preference_pairs(
            cands_by_task,
            lam=0.05,
            min_margin=0.02,
            lexicographic=True,
            w_main=1.0,
            w_aux=0.1,
            dag_aug_perms=3,
            seed=args.seed,
        )

        role_names = list(cfg["roles_dict"].keys())
        role_to_id = {r: i for i, r in enumerate(role_names)}
        id_to_role = {i: r for i, r in enumerate(role_names)}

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
            "min_num_nodes": 2,
            "num_node_labels": len(role_to_id) + 2,
            "num_edge_labels": 1,
            "agent_nums": 4,
        }
        model = ARGDesigner(a, stats)

        tr_stats = train_dag_dpo(
            model,
            pos_cands,
            pref_pairs,
            use_graph_dpo=True,
            sft_epochs=25,
            dpo_epochs=int(hp["dpo_epochs"]),
            lr_sft=1e-3,
            lr_dpo=float(hp["lr_dpo"]),
            beta=float(hp["beta"]),
            alpha_dpo=1.0,
            lam_pop=float(hp["lam_pop"]),
            batch_size=8,
            seed=args.seed,
            verbose=True,
        )

        dataset, _ = load_benchmark(b)
        eval_data = dataset[TRAIN_SPLIT_SIZE:]
        ev_v2 = await eval_variant(b, cfg, "Full-v2 (Tier 1)", model, eval_data, sentence_model)
        ev_v2["train_stats"] = tr_stats
        ev_v2["cv_hparams"] = hp

        # Load EXP-07 (v1) & EXP-01 (Official ARG-Designer) for side-by-side comparison
        exp07 = json.loads((work_dir / "full_summary_min2.json").read_text(encoding="utf-8"))
        by_v = {r["variant"]: r for r in exp07["results"]}
        v1 = by_v["Full (M1+M2: StructDec + Graph-DPO)"]
        v0 = by_v["w/o ALL (Official ARG-Designer, EXP-01)"]

        row = {"benchmark": b, "v2_tier1": ev_v2, "v1_exp07": v1, "official_exp01": v0}
        all_rows.append(row)
        (out_dir / f"{b}_tier1_vs_v1.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ STAGE A2: TIER 1 (v2) vs EXP-07 (v1) vs OFFICIAL ARG-DESIGNER ================", flush=True)
    for row in all_rows:
        b = row["benchmark"]
        v2, v1, v0 = row["v2_tier1"], row["v1_exp07"], row["official_exp01"]
        if b == "hotpotqa":
            print(
                f"[{b:10s}] Official: F1={v0['reward']*100:.2f}% (EM {v0['acc']*100:.2f}%, {v0['total_tokens']/1e3:.0f}K) | "
                f"v1(EXP07): F1={v1['reward']*100:.2f}% (EM {v1['acc']*100:.2f}%, {v1['total_tokens']/1e3:.0f}K) | "
                f"v2(Tier1): F1={v2['reward']*100:.2f}% (EM {v2['acc']*100:.2f}%, Nodes={v2['avg_nodes']:.2f}, {v2['total_tokens']/1e3:.0f}K)",
                flush=True,
            )
        else:
            print(
                f"[{b:10s}] Official: Acc={v0['acc']*100:.2f}% ({v0['total_tokens']/1e3:.0f}K) | "
                f"v1(EXP07): Acc={v1['acc']*100:.2f}% ({v1['total_tokens']/1e3:.0f}K) | "
                f"v2(Tier1): Acc={v2['acc']*100:.2f}% (Nodes={v2['avg_nodes']:.2f}, {v2['total_tokens']/1e3:.0f}K)",
                flush=True,
            )


if __name__ == "__main__":
    asyncio.run(main())
