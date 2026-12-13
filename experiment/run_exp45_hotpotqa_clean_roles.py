"""EXP-45: Clean 5-role QA pool on HotpotQA (30 train tasks + 160 held-out).

Fixes the first-principles root cause found in EXP-28 HotpotQA (51/160 = 31.9% of tasks recruited
the adversarial `Fake` lying agent, dragging EM from 71.4% down to 46.0% on those tasks):
1. Filters MMLU 11-role pool to 5 clean multi-hop reading/QA roles:
   Wiki Searcher, Knowlegable Expert, Critic, Historian, Lawyer (removes Fake/Doctor/Programmer/etc.).
2. Builds 6 orthogonal unique-role candidate chains per training task ([0:30], 30 tasks = 180 candidates).
3. Trains with exact EXP-18/36/38 unified hparams (use_struct_dec=True, sft=25, dpo=15, lr=1e-4, beta=0.15,
   lam_pop=0.05, no_repeat_roles=True, seed=42) and evaluates on 160 held-out tasks ([40:]).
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
from typing import Any, Dict, List, Tuple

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
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo

CLEAN_QA_ROLES = [
    "Wiki Searcher",
    "Knowlegable Expert",
    "Critic",
    "Historian",
    "Lawyer",
]

CANDIDATE_CHAINS: List[List[str]] = [
    ["Wiki Searcher", "Critic"],
    ["Knowlegable Expert", "Critic"],
    ["Wiki Searcher", "Knowlegable Expert"],
    ["Knowlegable Expert", "Wiki Searcher", "Critic"],
    ["Historian", "Wiki Searcher", "Critic"],
    ["Lawyer", "Knowlegable Expert", "Critic"],
]

TRAIN_POOL_SIZE = 30


def build_chain_graph(
    roles: List[str],
    clean_roles_dict: Dict[str, str],
    role_emb_map: Dict[str, torch.Tensor],
) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles):
        g.add_node(
            i,
            role=r,
            description=clean_roles_dict[r],
            role_embedding=role_emb_map[r],
        )
        if i > 0:
            g.add_edge(i - 1, i)
    return g


async def run_one_graph(
    cfg: Dict[str, Any],
    rec: Dict[str, Any],
    g: nx.DiGraph,
    sem: asyncio.Semaphore,
) -> Tuple[float, float, str, int]:
    task_text = format_task("hotpotqa", rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    em, f1, meta = grade_record("hotpotqa", rec, str(raw_ans), "eval")
    est_tokens = g.number_of_nodes() * cfg["num_rounds"] * 800 + len(str(raw_ans)) // 3
    return float(em), float(f1), str(meta.get("Pred", "")), est_tokens


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp45_hotpotqa_clean_roles"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_domain_config("hotpotqa")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_QA_ROLES}
    all_records, _ = load_benchmark("hotpotqa")
    train_recs = all_records[:TRAIN_POOL_SIZE]
    eval_recs = all_records[TRAIN_SPLIT_SIZE:]

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_emb_map = {r: torch.tensor(sm.encode(desc), dtype=torch.float32) for r, desc in clean_roles_dict.items()}
    with (out_dir / "precomputed_role_embeddings.pkl").open("wb") as f:
        pickle.dump(role_emb_map, f)

    # Step 1: Build clean 5-role preference pool on 30 train tasks
    pool_path = out_dir / "enriched_pool.pt"
    if pool_path.exists():
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        print(f"[EXP-45 HotpotQA] Reusing cached pool: {pool_path}", flush=True)
    else:
        cache_path = out_dir / "train_cache.json"
        raw_cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        sem = asyncio.Semaphore(8)
        lock = asyncio.Lock()
        total_jobs = len(train_recs) * len(CANDIDATE_CHAINS)
        done_jobs = len(raw_cache)
        t0 = time.time()

        async def eval_pair(idx: int, rec: Dict[str, Any], c_idx: int) -> None:
            nonlocal done_jobs
            tid = rec.get("id", f"hotpotqa_{idx}")
            key = f"{tid}__c{c_idx}"
            if key in raw_cache:
                return
            g = build_chain_graph(CANDIDATE_CHAINS[c_idx], clean_roles_dict, role_emb_map)
            em, f1, pred, est_tok = await run_one_graph(cfg, rec, g, sem)
            async with lock:
                raw_cache[key] = {"tid": tid, "c_idx": c_idx, "em": em, "f1": f1, "pred": pred, "tokens": est_tok}
                done_jobs += 1
                if done_jobs % 20 == 0 or done_jobs == total_jobs:
                    cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")
                    print(f"[EXP-45 HotpotQA TRAIN] Done: {done_jobs}/{total_jobs} | elapsed={time.time() - t0:.1f}s", flush=True)

        await asyncio.gather(*[eval_pair(i, r, c_idx) for i, r in enumerate(train_recs) for c_idx in range(len(CANDIDATE_CHAINS))])
        cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")

        for c_idx, chain in enumerate(CANDIDATE_CHAINS):
            ems = [raw_cache[f"{r.get('id', f'hotpotqa_{i}')}__c{c_idx}"]["em"] for i, r in enumerate(train_recs)]
            f1s = [raw_cache[f"{r.get('id', f'hotpotqa_{i}')}__c{c_idx}"]["f1"] for i, r in enumerate(train_recs)]
            print(f"[EXP-45 HotpotQA TRAIN SLOT {c_idx}] {chain} -> EM={np.mean(ems)*100:.2f}% | F1={np.mean(f1s)*100:.2f}%", flush=True)

        pool = {}
        for i, rec in enumerate(train_recs):
            tid = rec.get("id", f"hotpotqa_{i}")
            emb = torch.tensor(sm.encode(format_task("hotpotqa", rec)), device="cpu").float()
            cands = []
            for c_idx, chain in enumerate(CANDIDATE_CHAINS):
                g = build_chain_graph(chain, clean_roles_dict, role_emb_map)
                row = raw_cache[f"{tid}__c{c_idx}"]
                # Use balanced 0.5*EM + 0.5*F1 reward so DPO prefers concise exact answers without sacrificing F1
                sc = 0.5 * float(row["em"]) + 0.5 * float(row["f1"])
                cands.append(GraphCandidate(task_id=tid, task_embedding=emb, graph=g, score=sc, total_tokens=row["tokens"]))
            pool[tid] = cands
        torch.save(pool, pool_path)

    # Step 2: Train with exact EXP-18/36/38 unified hparams
    pos_cands, pref_pairs, pair_stats = build_preference_pairs(pool)
    print(f"[EXP-45 HotpotQA] pos_cands={len(pos_cands)}, pref_pairs={len(pref_pairs)}, stats={pair_stats}", flush=True)
    args_obj, data_stats = build_domain_args("hotpotqa", out_dir, clean_roles_dict)
    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        sft_epochs=25,
        dpo_epochs=15,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    model.eval()
    torch.save(model.state_dict(), out_dir / "exp45_model.pth")

    # Step 3: Evaluate on 160 held-out tasks ([40:])
    per_task_path = out_dir / "hotpotqa_eval_per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            existing[row["task_id"]] = row
        print(f"[EXP-45 HotpotQA EVAL] Resuming {len(existing)}/{len(eval_recs)}", flush=True)

    sampled_graphs: Dict[str, Tuple[nx.DiGraph, List[str]]] = {}
    combo_counter: Counter = Counter()
    size_counter: Counter = Counter()
    dup_tasks = 0
    for i, rec in enumerate(eval_recs):
        tid = rec.get("id", f"hotpotqa_{TRAIN_SPLIT_SIZE + i}")
        emb = torch.tensor(sm.encode(format_task("hotpotqa", rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = [g.nodes[n].get("role", "") for n in sorted(g.nodes())]
        combo_counter[tuple(roles)] += 1
        size_counter[len(roles)] += 1
        if len(roles) != len(set(roles)):
            dup_tasks += 1
        sampled_graphs[tid] = (g, roles)

    print(f"[EXP-45 HotpotQA EVAL] Sampled sizes={dict(size_counter)} | top combos={combo_counter.most_common(5)} | dups={dup_tasks}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)
    t_eval = time.time()

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec.get("id", f"hotpotqa_{TRAIN_SPLIT_SIZE + i}")
        if tid in existing:
            return
        g, roles = sampled_graphs[tid]
        em, f1, pred, _ = await run_one_graph(cfg, rec, g, sem)
        row = {
            "task_id": tid,
            "gold": str(rec["answer"]),
            "pred": pred,
            "acc": em,
            "reward": f1,
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_recs):
                ordered = [existing[r.get("id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}")] for idx, r in enumerate(eval_recs) if r.get("id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}") in existing]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                cur_em = float(np.mean([x["acc"] for x in ordered])) * 100.0
                cur_f1 = float(np.mean([x["reward"] for x in ordered])) * 100.0
                c_now = read_counters()
                print(
                    f"[EXP-45 HotpotQA EVAL] Done: {done_cnt}/{len(eval_recs)} | "
                    f"EM={cur_em:.2f}% | F1={cur_f1:.2f}% | tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t_eval:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_recs)])
    counters = read_counters()
    ordered_all = [existing[r.get("id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}")] for idx, r in enumerate(eval_recs)]
    per_task_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "benchmark": "hotpotqa",
        "train_tasks": TRAIN_POOL_SIZE,
        "clean_roles": CLEAN_QA_ROLES,
        "total_heldout": len(ordered_all),
        "em_acc": round(float(np.mean([x["acc"] for x in ordered_all])) * 100.0, 2),
        "f1_acc": round(float(np.mean([x["reward"] for x in ordered_all])) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "duplicate_role_tasks": dup_tasks,
        "size_dist": dict(size_counter),
        "top_combos": [{"roles": list(k), "count": v} for k, v in combo_counter.most_common(6)],
        **counters,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-45 HotpotQA] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
