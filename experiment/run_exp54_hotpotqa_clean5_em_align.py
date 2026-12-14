"""EXP-54: HotpotQA (30 train -> 160 held-out) with Work-1's exact clean 5 roles + verbatim spanfix + EM-first DPO.

100% aligned with Work-1 (GDesigner) protocol:
- Clean 5-role pool identical to Work-1: ["Knowlegable Expert", "Critic", "Mathematician", "Economist", "Lawyer"]
  (0 Fake, 0 Programmer).
- Verbatim Work-1 `spanfix` HotpotQAPromptSet active on BOTH worker agents (graph.py fixed) and FinalRefer.
- 30 train tasks [0:30], 6 diverse no-repeat topologies (3x 2-node + 3x 3-node), scored by EM-first composite
  `score = 0.8 * em + 0.2 * f1` so exact-match topologies strictly dominate verbose spans.
- Unified DAG-DPO-ARG v2 hyperparameters (`use_struct_dec=True`, `sft=25`, `dpo=15`, `lr=1e-4`, `beta=0.15`,
  `lam_pop=0.05`, `node_loss_alpha=0.5`, `no_repeat_roles=True`, `seed=42`).
- Strictly isolated 160 held-out tasks [40:200] with exact zero-race Token/API counters.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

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
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp48_hotpotqa_prompt_align import HotpotQASpanfixPromptSet
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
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
    set_random_seed,
    train_dag_dpo,
)

# 100% identical to Work-1's HotpotQA 5-role pool
CLEAN_HOTPOT_ROLES = ["Knowlegable Expert", "Critic", "Mathematician", "Economist", "Lawyer"]

TRAIN_SLOTS = [
    ["Knowlegable Expert", "Critic"],
    ["Knowlegable Expert", "Lawyer"],
    ["Knowlegable Expert", "Mathematician"],
    ["Knowlegable Expert", "Critic", "Lawyer"],
    ["Knowlegable Expert", "Mathematician", "Critic"],
    ["Knowlegable Expert", "Economist", "Critic"],
]


def build_chain(roles: List[str], roles_dict: Dict[str, str], role_embs: Dict[str, torch.Tensor]) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles):
        g.add_node(i, role=r, description=roles_dict[r], role_embedding=role_embs[r])
        if i > 0:
            g.add_edge(i - 1, i)
    return g


async def run_one_hotpot(rec: Dict[str, Any], g: nx.DiGraph, sem: asyncio.Semaphore) -> Dict[str, Any]:
    task_text = format_task("hotpotqa", rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(domain="hotpotqa", llm_name="qwen-flash", decision_method="FinalRefer", pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=120)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    em, f1, _ = grade_record("hotpotqa", rec, str(raw_ans), "eval")
    return {"em": float(em), "f1": float(f1), "raw": str(raw_ans)}


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    # Activate 100% verbatim Work-1 spanfix HotpotQAPromptSet on both workers and decision maker
    PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQASpanfixPromptSet

    out_dir = REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        print("[EXP-54] Already complete:", summary_path.read_text(encoding="utf-8"))
        return

    cfg = get_domain_config("hotpotqa")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_HOTPOT_ROLES}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_embs = {r: torch.tensor(sm.encode(f"{r}: {desc}")).float() for r, desc in clean_roles_dict.items()}
    with (out_dir / "precomputed_role_embeddings.pkl").open("wb") as f:
        pickle.dump(role_embs, f)

    all_records, _ = load_benchmark("hotpotqa")
    train_pairs = [(f"hotpotqa_{i}", all_records[i]) for i in range(30)]
    eval_pairs = [(f"hotpotqa_{i}", all_records[i]) for i in range(TRAIN_SPLIT_SIZE, len(all_records))]

    # -------- Stage 1: Build clean 30-task preference pool --------
    pool_path = out_dir / "enriched_pool.pt"
    if pool_path.exists():
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        print(f"[EXP-54] Loaded cached enriched_pool.pt ({len(pool)} tasks)", flush=True)
    else:
        reset_counters()
        t_tr = time.time()
        sem = asyncio.Semaphore(8)
        lock = asyncio.Lock()
        pool: Dict[str, List[GraphCandidate]] = {tid: [] for tid, _ in train_pairs}
        slot_em = Counter()
        done_jobs = 0
        total_jobs = len(train_pairs) * len(TRAIN_SLOTS)

        task_embs = {tid: torch.tensor(sm.encode(format_task("hotpotqa", rec))).float() for tid, rec in train_pairs}

        async def eval_slot(tid: str, rec: Dict[str, Any], s_idx: int, roles: List[str]) -> None:
            nonlocal done_jobs
            g = build_chain(roles, clean_roles_dict, role_embs)
            res = await run_one_hotpot(rec, g, sem)
            # EM-first composite score (EM dominates F1, both dominate token cost)
            score = round(0.8 * res["em"] + 0.2 * res["f1"], 4)
            # Approximate per-graph relative cost proportional to node count (2 vs 3) for clean tie-breaking
            rel_tok = 9500 * len(roles)
            cand = GraphCandidate(
                task_id=tid,
                graph=g,
                task_embedding=task_embs[tid],
                score=score,
                total_tokens=rel_tok,
            )
            async with lock:
                pool[tid].append(cand)
                slot_em[s_idx] += int(res["em"] >= 0.5)
                done_jobs += 1
                if done_jobs % 30 == 0 or done_jobs == total_jobs:
                    c_now = read_counters()
                    print(
                        f"[EXP-54 TRAIN] Done: {done_jobs}/{total_jobs} | "
                        f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t_tr:.1f}s",
                        flush=True,
                    )

        jobs = [eval_slot(tid, rec, si, roles) for tid, rec in train_pairs for si, roles in enumerate(TRAIN_SLOTS)]
        await asyncio.gather(*jobs)
        for si, roles in enumerate(TRAIN_SLOTS):
            print(f"[EXP-54 TRAIN SLOT {si}] {roles} -> EM {slot_em[si]}/30 ({slot_em[si]/30*100:.2f}%)", flush=True)
        torch.save(pool, pool_path)

    # -------- Stage 2: Train DAG-DPO-ARG v2 on CPU (0 API) --------
    pos_cands, pref_pairs, c_ref = build_preference_pairs(
        pool, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=2, seed=42
    )
    print(f"[EXP-54] pos_cands={len(pos_cands)}, pref_pairs={len(pref_pairs)}, c_ref={c_ref:.1f}", flush=True)

    args_obj, data_stats = build_domain_args("hotpotqa", out_dir, clean_roles_dict)
    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    t_fit = time.time()
    train_dag_dpo(
        model=model,
        pos_candidates=pos_cands,
        pref_pairs=pref_pairs,
        use_graph_dpo=True,
        sft_epochs=25,
        dpo_epochs=15,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        label_smoothing=0.05,
        alpha_mle=0.1,
        batch_size=8,
        seed=42,
    )
    model.eval()
    torch.save(model.state_dict(), out_dir / "exp54_model.pth")
    print(f"[EXP-54] Trained DAG-DPO-ARG v2 in {time.time() - t_fit:.1f}s (CPU)", flush=True)

    # -------- Stage 3: Strictly Isolated 160 Held-Out Evaluation --------
    sampled_graphs = {}
    size_cnt = Counter()
    combo_cnt = Counter()
    for tid, rec in eval_pairs:
        emb = torch.tensor(sm.encode(format_task("hotpotqa", rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        nodes = sorted(g.nodes())
        roles = tuple(g.nodes[n].get("role", "") for n in nodes)
        size_cnt[len(nodes)] += 1
        combo_cnt[roles] += 1
        sampled_graphs[tid] = (g, len(nodes), list(roles), len(roles) != len(set(roles)))

    print(
        f"[EXP-54 EVAL] Sampled sizes={dict(size_cnt)} | top combos={combo_cnt.most_common(6)}",
        flush=True,
    )

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    results: Dict[str, Dict[str, Any]] = {}
    done_cnt = 0

    async def eval_one(tid: str, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        g, n_nodes, roles, has_dup = sampled_graphs[tid]
        res = await run_one_hotpot(rec, g, sem)
        async with lock:
            results[tid] = {
                "task_id": tid,
                "em": res["em"],
                "f1": res["f1"],
                "num_nodes": n_nodes,
                "roles": roles,
                "has_dup": has_dup,
            }
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_pairs):
                c_now = read_counters()
                cur_em = np.mean([x["em"] for x in results.values()]) * 100.0
                cur_f1 = np.mean([x["f1"] for x in results.values()]) * 100.0
                print(
                    f"[EXP-54 EVAL] Done: {done_cnt}/160 | EM={cur_em:.2f}% | F1={cur_f1:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(tid, rec) for tid, rec in eval_pairs])
    counters = read_counters()
    ordered = [results[tid] for tid, _ in eval_pairs]
    (out_dir / "per_task.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "benchmark": "hotpotqa",
        "clean_roles": CLEAN_HOTPOT_ROLES,
        "prompt_variant": "work1_verbatim_spanfix",
        "num_rounds": 2,
        "total_heldout": len(ordered),
        "solved_em": sum(1 for x in ordered if x["em"] >= 0.5),
        "accuracy_em": round(float(np.mean([x["em"] for x in ordered]) * 100.0), 2),
        "reward_f1": round(float(np.mean([x["f1"] for x in ordered]) * 100.0), 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered if x["has_dup"]),
        "size_dist": {str(k): v for k, v in sorted(size_cnt.items())},
        "top_combos": [{"roles": list(k), "count": v} for k, v in combo_cnt.most_common(6)],
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-54] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
