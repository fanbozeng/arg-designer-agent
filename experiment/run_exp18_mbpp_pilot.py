"""EXP-18 Pilot on MBPP+: no_repeat_roles + semantic-matched & multi-temp candidate pool.

Fixes the 100% ('Programming Expert' x 5) parrot-role collapse on MBPP+ by:
1. Enriching the 30-task MBPP+ pool with 2 semantic-matched Chain graphs (Top-2/3 roles,
   with full role_embedding) + 3 on-policy multi-temp graphs (T in {0.8, 1.1, 1.4})
   with no_repeat_roles=True.
2. Training with node_loss_alpha=0.5, sft_epochs=25, dpo_epochs=15, lr_dpo=1e-4, lam_pop=0.05 across 3 seeds.
3. Evaluating seed=42 on all 338 held-out MBPP+ tasks with no_repeat_roles=True.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import networkx as nx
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

from mas_framework.graph.graph import TestGraph
from mas_framework.utils.globals import CompletionTokens, PromptTokens
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_exp18_humaneval_pilot import nx_from_chain_roles, semantic_top_roles
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
)
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo


def build_mbpp_args(data_dir: Path, roles_dict: Dict[str, str], min_nodes: int = 2, max_nodes: int = 5):
    role_names = list(roles_dict.keys())
    role_mapping = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    args_obj = Args()
    args_obj.dataset = "mbpp_plus"
    args_obj.data_dir = str(data_dir)
    args_obj.device = "cpu"
    args_obj.is_dag = True
    args_obj.use_struct_dec = True
    args_obj.d_struct = 64
    args_obj.struct_num_layers = 1
    args_obj.learnable_end_emb = False
    args_obj.role_mapping = role_mapping
    args_obj.id_to_role = id_to_role
    args_obj.num_nodes_to_consider = 4
    args_obj.max_prev_node = 4
    args_obj.max_head_and_tail = None
    args_obj.hidden_size_node_level_transformer = 64
    args_obj.hidden_size_edge_level_transformer = 64
    args_obj.embedding_size_node_level_transformer = 64
    args_obj.embedding_size_edge_level_transformer = 64
    args_obj.embedding_size_node_output = 64
    args_obj.embedding_size_edge_output = 64
    args_obj.num_layers = 1
    args_obj.num_heads = 2
    args_obj.dropout = 0.0
    args_obj.node_loss_alpha = 0.5
    data_stats = {
        "min_num_nodes": min_nodes,
        "max_num_nodes": max_nodes,
        "num_roles": len(role_names),
        "embedding_dim": 384,
        "num_node_labels": len(role_names),
        "num_edge_labels": 1,
    }
    return args_obj, data_stats


def make_model(args_obj: Any, data_stats: Dict[str, Any]) -> ARGDesigner:
    return ARGDesigner(args=args_obj, data_statistics=data_stats).to(args_obj.device)


async def score_mbpp_graph(
    cfg: Dict[str, Any],
    rec: Dict[str, Any],
    g: nx.DiGraph,
    llm_name: str = "qwen-flash",
) -> Tuple[float, int]:
    task_text = format_task("mbpp_plus", rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(
        domain=cfg["domain"],
        llm_name=llm_name,
        decision_method=cfg["decision_method"],
        pyg_data=pyg_data,
    )
    before_pt = PromptTokens.instance().value
    before_ct = CompletionTokens.instance().value
    try:
        raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=90)
        if isinstance(raw_ans, list):
            raw_ans = raw_ans[0] if raw_ans else ""
    except Exception:
        raw_ans = ""
    used_tokens = int((PromptTokens.instance().value - before_pt) + (CompletionTokens.instance().value - before_ct))
    acc, _, _ = grade_record("mbpp_plus", rec, str(raw_ans), "exp18")
    return float(acc), used_tokens


async def enrich_mbpp_pool(
    cfg: Dict[str, Any],
    train_data: Sequence[Dict[str, Any]],
    cands_raw: Dict[str, List[GraphCandidate]],
    args_obj: Any,
    data_stats: Dict[str, Any],
    cache_path: Path,
    llm_name: str = "qwen-flash",
) -> Dict[str, List[GraphCandidate]]:
    if cache_path.exists():
        print(f"[EXP-18 MBPP+] Loading cached enriched pool from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("[EXP-18 MBPP+] Step A: Warm-starting SFT model on existing 30-task pool...")
    set_random_seed(42)
    sft_model = make_model(args_obj, data_stats)
    pos_cands_raw, pref_pairs_raw, _ = build_preference_pairs(cands_raw)
    train_dag_dpo(sft_model, pos_cands_raw, pref_pairs_raw, sft_epochs=25, dpo_epochs=0, lr_sft=1e-4, seed=42)
    sft_model.eval()
    precomp_role_embs = sft_model.precomputed_embeddings

    total_new_graphs = 0
    total_tokens = 0
    sem = asyncio.Semaphore(6)
    tids = list(cands_raw.keys())

    async def process_one(idx: int, tid: str) -> Tuple[str, List[GraphCandidate]]:
        nonlocal total_new_graphs, total_tokens
        rec = train_data[idx]
        existing_cands = list(cands_raw[tid])
        task_emb = existing_cands[0].task_embedding
        seen_role_tuples = {
            tuple(c.graph.nodes[n]["role"] for n in sorted(c.graph.nodes()))
            for c in existing_cands
        }

        new_graphs: List[nx.DiGraph] = []
        for k in (2, 3):
            r_top = semantic_top_roles(task_emb, precomp_role_embs, k)
            if tuple(r_top) not in seen_role_tuples:
                seen_role_tuples.add(tuple(r_top))
                new_graphs.append(nx_from_chain_roles(r_top, cfg["roles_dict"], task_emb, precomp_role_embs))

        for temp in (0.8, 1.1, 1.4):
            for _attempt in range(5):
                gs = sft_model.sample(
                    num_samples=1,
                    batch_size=1,
                    task_embedding=task_emb,
                    no_repeat_roles=True,
                    temperature=temp,
                )
                if gs and gs[0].number_of_nodes() >= 2:
                    g = gs[0]
                    rt = tuple(g.nodes[n]["role"] for n in sorted(g.nodes()))
                    if len(rt) == len(set(rt)) and rt not in seen_role_tuples:
                        seen_role_tuples.add(rt)
                        new_graphs.append(g)
                        break

        new_cands: List[GraphCandidate] = []
        for g in new_graphs:
            async with sem:
                acc, tok = await score_mbpp_graph(cfg, rec, g, llm_name=llm_name)
            total_tokens += tok
            total_new_graphs += 1
            new_cands.append(
                GraphCandidate(
                    task_id=tid,
                    graph=g,
                    task_embedding=task_emb,
                    score=acc,
                    total_tokens=tok,
                )
            )
        return tid, existing_cands + new_cands

    pairs_res = await asyncio.gather(*[process_one(i, tid) for i, tid in enumerate(tids)])
    enriched = {tid: cands for tid, cands in pairs_res}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(enriched, cache_path)
    print(f"[EXP-18 MBPP+] Enriched pool saved to {cache_path}: +{total_new_graphs} new graphs, {total_tokens} tokens")
    return enriched


async def eval_mbpp_heldout(
    cfg: Dict[str, Any],
    model: ARGDesigner,
    eval_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    out_json: Path,
    llm_name: str = "qwen-flash",
) -> Dict[str, Any]:
    model.eval()
    sem = asyncio.Semaphore(6)

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        task_text = format_task("mbpp_plus", rec)
        tid = rec.get("task_id", f"mbpp_plus_{TRAIN_SPLIT_SIZE + idx}")
        emb = torch.tensor(sentence_model.encode(task_text), device="cpu").float()
        gs = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)
        g = gs[0]
        roles = [g.nodes[n]["role"] for n in sorted(g.nodes())]
        async with sem:
            acc, tok = await score_mbpp_graph(cfg, rec, g, llm_name=llm_name)
        return {
            "task_id": tid,
            "acc": acc,
            "num_nodes": len(roles),
            "num_edges": g.number_of_edges(),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
            "tokens": tok,
        }

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    acc_mean = float(np.mean([r["acc"] for r in results])) * 100.0
    avg_nodes = float(np.mean([r["num_nodes"] for r in results]))
    dup_cnt = sum(1 for r in results if r["has_duplicate_roles"])
    tot_tok = sum(r["tokens"] for r in results)
    role_dist = Counter(tuple(r["roles"]) for r in results).most_common(5)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "accuracy": acc_mean,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_cnt,
        "total_tokens": tot_tok,
        "top_role_combos": [[list(k), v] for k, v in role_dist],
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/exp18_mbpp_plus")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_domain_config("mbpp_plus")
    all_records, _ = load_benchmark("mbpp_plus")
    train_data = all_records[:TRAIN_SPLIT_SIZE]
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    data_dir = REPO_ROOT / "results/pilot_dag_dpo_mbpp_plus"
    cands_raw = torch.load(data_dir / "cold_start_pool.pt", map_location="cpu", weights_only=False)
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    args_obj, data_stats = build_mbpp_args(data_dir, cfg["roles_dict"])

    enriched_pool = await enrich_mbpp_pool(
        cfg, train_data, cands_raw, args_obj, data_stats, out_dir / "enriched_pool.pt"
    )

    _, pairs_before, _ = build_preference_pairs(cands_raw)
    pos_cands_enr, pairs_after, _ = build_preference_pairs(enriched_pool)
    corr_before = sum(1 for p in pairs_before if getattr(p, "pair_type", None) == "correctness" or getattr(p, "tier", None) == "main")
    corr_after = sum(1 for p in pairs_after if getattr(p, "pair_type", None) == "correctness" or getattr(p, "tier", None) == "main")
    print(f"[EXP-18 MBPP+] Pairs before: {len(pairs_before)} (main={corr_before}) -> after: {len(pairs_after)} (main={corr_after})")

    seed_stats = []
    model_seed42 = None
    for seed in (42, 43, 44):
        set_random_seed(seed)
        m = make_model(args_obj, data_stats)
        train_dag_dpo(
            m,
            pos_cands_enr,
            pairs_after,
            sft_epochs=25,
            dpo_epochs=15,
            lr_sft=1e-4,
            lr_dpo=1e-4,
            beta=0.15,
            lam_pop=0.05,
            seed=seed,
        )
        m.eval()
        local_nodes = []
        local_dups = 0
        for tid, cands in enriched_pool.items():
            gs = m.sample(num_samples=1, batch_size=1, task_embedding=cands[0].task_embedding, no_repeat_roles=True)
            g = gs[0]
            r_list = [g.nodes[n]["role"] for n in g.nodes()]
            local_nodes.append(len(r_list))
            if len(r_list) != len(set(r_list)):
                local_dups += 1
        seed_stats.append(
            {
                "seed": seed,
                "avg_nodes": float(np.mean(local_nodes)),
                "max_nodes": int(np.max(local_nodes)),
                "dup_tasks": local_dups,
            }
        )
        print(f"[EXP-18 MBPP+] Seed {seed} local 30-task sample: avg_nodes={np.mean(local_nodes):.2f}, max={np.max(local_nodes)}, dups={local_dups}")
        if seed == 42:
            model_seed42 = m

    eval_summary = await eval_mbpp_heldout(
        cfg, model_seed42, eval_data, sentence_model, out_dir / "mbpp_plus_exp18_per_task.json"
    )
    summary = {
        "pairs_before": len(pairs_before),
        "corr_before": corr_before,
        "pairs_after": len(pairs_after),
        "corr_after": corr_after,
        "seed_stability": seed_stats,
        "heldout_eval": eval_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-18 MBPP+] FINAL SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
