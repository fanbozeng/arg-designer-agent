"""Stage 1 Single-Domain Pilot (MBPP+): 4-Row Ablation of DAG-DPO-ARG.

Strictly matched to EXP-01 (Official ARG-Designer on MBPP+):
  - Same model (`qwen-flash`), T=1.0, max_tokens=1000, num_rounds=2
  - Same CODE_ROLES, CodeWriting, FinalWriteCode, TestGraph, grade_record("mbpp_plus")
  - Cold-start preference pool on first 30 MBPP+ train tasks across [Chain-1, Chain-2, Chain-3, Star-4]
  - Local PyTorch training of 3 new variants (Full, w/o M1 StructDec, w/o M2 Graph-DPO)
  - Held-out evaluation on first 60 MBPP+ test tasks (eval_data[:60])
  - 4th row (w/o ALL = Official ARG-Designer) loaded directly from EXP-01 (0 extra API calls)
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import pickle
import random
import sys
import time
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
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import (
    GraphCandidate,
    build_preference_pairs,
    train_dag_dpo,
)
from experiment.utils import convert_to_pyg_graph, generate_graph, get_kwargs
from mas_framework.graph.graph import Graph, TestGraph
from mas_framework.prompt.humaneval_prompt_set import ROLE_DESCRIPTION as CODE_ROLES


def make_candidate_kwargs(mode: str, n: int) -> Dict[str, Any]:
    if n == 1:
        return {
            "fixed_spatial_masks": [[0]],
            "fixed_temporal_masks": [[0]],
            "node_kwargs": [{}],
        }
    return get_kwargs(mode, n)


def pyg_to_nx_dag(flow_g: Any, role_emb_map: Dict[str, torch.Tensor], default_role: str) -> nx.DiGraph:
    """Convert an executed PyG flow graph to nx.DiGraph with role & role_embedding attributes."""
    G = nx.DiGraph()
    roles: List[str] = []
    if hasattr(flow_g, "x") and isinstance(flow_g.x, list):
        for item in flow_g.x:
            if isinstance(item, dict) and "role" in item:
                roles.append(str(item["role"]))
            else:
                roles.append(default_role)
    elif hasattr(flow_g, "roles") and flow_g.roles:
        roles = [str(r) for r in flow_g.roles]
    elif hasattr(flow_g, "x") and hasattr(flow_g.x, "shape"):
        roles = [default_role] * int(flow_g.x.shape[0])

    for idx, r in enumerate(roles):
        r_str = r if r in role_emb_map else default_role
        G.add_node(idx, role=r_str, role_embedding=role_emb_map[r_str].detach().cpu().numpy())

    if hasattr(flow_g, "edge_index") and flow_g.edge_index is not None and flow_g.edge_index.numel() > 0:
        ei = flow_g.edge_index.detach().cpu().numpy()
        for k in range(ei.shape[1]):
            u, v = int(ei[0, k]), int(ei[1, k])
            if 0 <= u < v < len(roles):
                G.add_edge(u, v, label=1)
    return G


async def collect_cold_start_pool(
    train_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    role_emb_map: Dict[str, torch.Tensor],
    cache_path: Path,
    llm_name: str = "qwen-flash",
    num_rounds: int = 2,
    batch_size: int = 4,
) -> Dict[str, List[GraphCandidate]]:
    """Collect BOTH positive and negative candidate graphs (1..4 nodes) on 30 MBPP+ train tasks."""
    if cache_path.exists():
        print(f"[ColdStart] Reusing cached preference pool: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    candidate_configs = [("Chain", 1), ("Chain", 2), ("Chain", 3), ("Star", 4)]
    default_role = next(iter(CODE_ROLES.keys()))
    cands_by_task: Dict[str, List[GraphCandidate]] = {}

    # Pre-encode task embeddings
    task_texts = [format_task("mbpp_plus", rec) for rec in train_data]
    task_embs = [torch.tensor(sentence_model.encode(tt)).float() for tt in task_texts]
    task_ids = [rec.get("task_id", f"mbpp_tr_{i}") for i, rec in enumerate(train_data)]

    reset_counters()
    t0 = time.time()
    for mode_name, agent_num in candidate_configs:
        kw = make_candidate_kwargs(mode_name, agent_num)
        base_graph = Graph(
            domain="humaneval",
            llm_name=llm_name,
            agent_names=["CodeWriting"] * agent_num,
            decision_method="FinalWriteCode",
            **kw,
        )
        n_ok = 0
        for ib in range(math.ceil(len(train_data) / batch_size)):
            b_start = ib * batch_size
            b_end = min(len(train_data), b_start + batch_size)
            before = read_counters()
            coros, metas = [], []
            for idx in range(b_start, b_end):
                rg = copy.deepcopy(base_graph)
                flow_g = rg.to_pyg_graph({"task": task_texts[idx]})
                tg = TestGraph(
                    domain="humaneval",
                    llm_name=llm_name,
                    decision_method="FinalWriteCode",
                    pyg_data=flow_g,
                )
                coros.append(tg.arun({"task": task_texts[idx]}, num_rounds))
                metas.append((idx, flow_g))
            results = await asyncio.gather(*coros, return_exceptions=True)
            after = read_counters()
            batch_tok = max(1, int((after["total_tokens"] - before["total_tokens"]) / max(len(metas), 1)))

            for res, (idx, flow_g) in zip(results, metas):
                ans_text = "" if isinstance(res, Exception) else (res[0] if isinstance(res, list) and res else str(res))
                acc, _, _ = grade_record("mbpp_plus", train_data[idx], ans_text, "cold_start")
                nxg = pyg_to_nx_dag(flow_g, role_emb_map, default_role)
                tid = task_ids[idx]
                cands_by_task.setdefault(tid, []).append(
                    GraphCandidate(
                        task_id=tid,
                        graph=nxg,
                        task_embedding=task_embs[idx],
                        score=float(acc),
                        total_tokens=batch_tok,
                    )
                )
                if acc >= 1.0:
                    n_ok += 1
        print(
            f"[ColdStart] {mode_name}-{agent_num} done ({time.time()-t0:.1f}s) | "
            f"solved={n_ok}/{len(train_data)} | cum_calls={read_counters()['api_calls']:.0f}",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cands_by_task, cache_path)
    print(f"[ColdStart] Saved pool -> {cache_path} | stats={read_counters()}", flush=True)
    return cands_by_task


async def eval_variant(
    name: str,
    model: ARGDesigner,
    eval_data: Sequence[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    llm_name: str = "qwen-flash",
    num_rounds: int = 2,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Evaluate a trained ARGDesigner variant on held-out MBPP+ test tasks."""
    model.eval()
    reset_counters()
    t0 = time.time()
    ev_acc, ev_total = 0.0, 0
    node_counts, edge_counts = [], []
    per_task = []

    for ib in range(math.ceil(len(eval_data) / batch_size)):
        batch = eval_data[ib * batch_size : (ib + 1) * batch_size]
        coros, metas = [], []
        for idx_in_b, rec in enumerate(batch):
            task_text = format_task("mbpp_plus", rec)
            tid = rec.get("task_id", f"mbpp_ev_{ib*batch_size+idx_in_b}")
            emb = torch.tensor(sentence_model.encode(task_text), device="cpu").float()
            gen_graphs = generate_graph(model, emb, CODE_ROLES, tid)
            if gen_graphs and gen_graphs[0].number_of_nodes() > 0:
                g = gen_graphs[0]
                node_counts.append(g.number_of_nodes())
                edge_counts.append(g.number_of_edges())
                pyg_data = convert_to_pyg_graph(g, task_text)
                fallback = False
            else:
                fg = Graph(
                    domain="humaneval",
                    llm_name=llm_name,
                    agent_names=["CodeWriting"] * 2,
                    decision_method="FinalWriteCode",
                    **get_kwargs("Chain", 2),
                )
                node_counts.append(2)
                edge_counts.append(1)
                pyg_data = fg.to_pyg_graph({"task": task_text})
                fallback = True
            tg = TestGraph(
                domain="humaneval",
                llm_name=llm_name,
                decision_method="FinalWriteCode",
                pyg_data=pyg_data,
            )
            coros.append(tg.arun({"task": task_text}, num_rounds=num_rounds))
            metas.append((rec, tid, node_counts[-1], edge_counts[-1], fallback))

        results = await asyncio.gather(*coros, return_exceptions=True)
        for (rec, tid, nn, ne, fb), res in zip(metas, results):
            ans_text = "" if isinstance(res, Exception) else (res[0] if isinstance(res, list) and res else str(res))
            acc, _, _ = grade_record("mbpp_plus", rec, ans_text, "eval")
            ev_acc += acc
            ev_total += 1
            per_task.append({"task_id": tid, "acc": acc, "nodes": nn, "edges": ne, "fallback": fb})

    c = read_counters()
    out = {
        "variant": name,
        "acc": ev_acc / max(ev_total, 1),
        "solved": ev_acc,
        "total": ev_total,
        "avg_nodes": float(np.mean(node_counts)) if node_counts else 0.0,
        "avg_edges": float(np.mean(edge_counts)) if edge_counts else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        **c,
    }
    print(
        f"[Eval {name}] Acc={out['acc']*100:.2f}% ({ev_acc:.0f}/{ev_total}) | "
        f"AvgNodes={out['avg_nodes']:.2f}, AvgEdges={out['avg_edges']:.2f} | "
        f"Tok={out['total_tokens']/1e3:.1f}K, Calls={out['api_calls']:.0f} ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_nodes", type=int, default=1, help="Minimum nodes in candidate/generated DAGs (1 or 2)")
    cli_args = parser.parse_args()
    min_nodes = int(cli_args.min_nodes)

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    work_dir = REPO_ROOT / "results/pilot_dag_dpo_mbpp"
    work_dir.mkdir(parents=True, exist_ok=True)

    dataset, _ = load_benchmark("mbpp_plus")
    train_data = dataset[:30]
    eval_data = dataset[TRAIN_SPLIT_SIZE : TRAIN_SPLIT_SIZE + 60]
    eval_ids = [r["task_id"] for r in eval_data]

    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Prepare precomputed role embeddings matching CODE_ROLES
    role_names = list(CODE_ROLES.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    role_emb_map = {
        r: torch.tensor(sentence_model.encode(f"{r}: {CODE_ROLES[r]}")).float() for r in role_names
    }
    emb_pkl = work_dir / "precomputed_role_embeddings.pkl"
    with open(emb_pkl, "wb") as f:
        pickle.dump(role_emb_map, f)

    # Step 1: Cold-start preference pool on 30 train tasks
    cands_by_task = await collect_cold_start_pool(
        train_data, sentence_model, role_emb_map, work_dir / "cold_start_pool.pt"
    )
    if min_nodes > 1:
        cands_by_task = {
            tid: [c for c in cs if c.graph.number_of_nodes() >= min_nodes]
            for tid, cs in cands_by_task.items()
        }
    pos_cands, pref_pairs, c_ref = build_preference_pairs(
        cands_by_task, lam=0.05, min_margin=0.015, max_pairs_per_task=6
    )
    n_corr = sum(1 for p in pref_pairs if p.pair_type == "correctness")
    n_pars = sum(1 for p in pref_pairs if p.pair_type == "parsimony")
    print(
        f"[Pairs] PosGraphs={len(pos_cands)}, PrefPairs={len(pref_pairs)} "
        f"(correctness={n_corr}, parsimony={n_pars}), c_ref={c_ref:.1f}",
        flush=True,
    )

    def build_model(use_struct_dec: bool) -> ARGDesigner:
        a = Args().update_args()
        a.device = "cpu"
        a.dataset = "humaneval"
        a.dataset_name = "humaneval"
        a.data_dir = str(work_dir)
        a.role_mapping = role_to_id
        a.id_to_role = id_to_role
        a.START_TOKEN_ID = len(role_to_id)
        a.END_TOKEN_ID = len(role_to_id) + 1
        a.is_dag = True
        a.max_prev_node = 4
        a.max_head_and_tail = None
        a.use_struct_dec = use_struct_dec
        a.struct_d_model = 128
        stats = {
            "max_num_nodes": 5,
            "min_num_nodes": min_nodes,
            "num_node_labels": len(role_to_id) + 2,
            "num_edge_labels": 1,
            "agent_nums": 4,
        }
        return ARGDesigner(a, stats)

    # Step 2 & 3: Train & Eval the 3 new ablation variants
    ablation_specs = [
        ("Full (M1+M2: StructDec + Graph-DPO)", True, True),
        ("w/o M1 (1D GRU + Graph-DPO)", False, True),
        ("w/o M2 (StructDec + Pos-Only MLE)", True, False),
    ]
    eval_results: List[Dict[str, Any]] = []

    for vname, use_m1, use_m2 in ablation_specs:
        print(f"\n=== Training {vname} ===", flush=True)
        model = build_model(use_struct_dec=use_m1)
        tr_stats = train_dag_dpo(
            model,
            pos_cands,
            pref_pairs,
            use_graph_dpo=use_m2,
            sft_epochs=35,
            dpo_epochs=30,
            lr_sft=1e-3,
            lr_dpo=3e-4,
            beta=0.2,
            alpha_dpo=1.0,
            batch_size=8,
            seed=seed,
            verbose=True,
        )
        print(f"  [TrainStats] {tr_stats}", flush=True)
        ev_out = await eval_variant(vname, model, eval_data, sentence_model)
        ev_out["train_stats"] = tr_stats
        eval_results.append(ev_out)

    # Step 4: Load Row 4 (w/o ALL = Official ARG-Designer from EXP-01 on exact same 60 eval_ids)
    exp01_path = REPO_ROOT / "results/5domain_baseline/argdesigner_mbpp_plus_seed42.json"
    exp01_recs = {r["TaskId"]: r for r in json.loads(exp01_path.read_text(encoding="utf-8"))}
    exp01_sub = [exp01_recs[tid] for tid in eval_ids if tid in exp01_recs]
    exp01_sum = json.loads((REPO_ROOT / "results/5domain_baseline/argdesigner_mbpp_plus_seed42_summary.json").read_text(encoding="utf-8"))
    avg_tok_per_task_exp01 = exp01_sum["eval"]["total_tokens"] / max(exp01_sum["eval"]["total"], 1)
    row4 = {
        "variant": "w/o ALL (Official ARG-Designer, EXP-01)",
        "acc": float(np.mean([float(r.get("Accuracy", r.get("Solved", 0.0))) for r in exp01_sub])),
        "solved": float(sum(float(r.get("Accuracy", r.get("Solved", 0.0))) for r in exp01_sub)),
        "total": len(exp01_sub),
        "avg_nodes": float(np.mean([float(r["Nodes"]) for r in exp01_sub])),
        "avg_edges": float(np.mean([float(r["Edges"]) for r in exp01_sub])),
        "total_tokens": avg_tok_per_task_exp01 * len(exp01_sub),
        "api_calls": 0.0,
    }
    eval_results.append(row4)

    summary = {
        "benchmark": "mbpp_plus",
        "min_nodes": min_nodes,
        "n_train": len(train_data),
        "n_eval": len(eval_data),
        "results": eval_results,
    }
    out_name = "pilot_summary.json" if min_nodes == 1 else f"pilot_summary_min{min_nodes}.json"
    out_path = work_dir / out_name
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ STAGE 1 MBPP+ 4-ROW ABLATION SUMMARY ================", flush=True)
    for r in eval_results:
        print(
            f"{r['variant']:42s} | Acc={r['acc']*100:5.2f}% ({r['solved']:.0f}/{r['total']}) | "
            f"Nodes={r['avg_nodes']:.2f} | Edges={r['avg_edges']:.2f} | Tok={r['total_tokens']/1e3:6.1f}K",
            flush=True,
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
