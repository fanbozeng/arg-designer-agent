"""EXP-38: Clean 5-role Math/Reasoning pool on AQuA-RAT (30 train tasks + 214 held-out).

Fixes the first-principles root cause found in EXP-18 AQuA (90.2% Critic+Historian, 0% Mathematician):
1. Filters MMLU 11-role pool to 5 clean math/reasoning roles:
   Mathematician, Programmer, Economist, Knowlegable Expert, Critic (removes Fake/Doctor/Lawyer/Historian/Psychologist/Wiki).
2. Builds 6 orthogonal unique-role candidate chains per training task ([0:30], 30 tasks = 180 candidates).
3. Trains with exact EXP-18/36 unified hparams (use_struct_dec=True, sft=25, dpo=15, lr=1e-4, beta=0.15,
   lam_pop=0.05, no_repeat_roles=True, seed=42) and evaluates on 214 held-out tasks ([40:]).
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
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, grade_record, load_benchmark
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo

CLEAN_MATH_ROLES = [
    "Mathematician",
    "Programmer",
    "Economist",
    "Knowlegable Expert",
    "Critic",
]

CANDIDATE_CHAINS: List[List[str]] = [
    ["Mathematician", "Critic"],
    ["Mathematician", "Programmer"],
    ["Mathematician", "Knowlegable Expert"],
    ["Mathematician", "Programmer", "Critic"],
    ["Mathematician", "Economist", "Critic"],
    ["Knowlegable Expert", "Mathematician", "Critic"],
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
) -> Tuple[float, str, int]:
    task_text = format_task("aqua", rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    acc, _, meta = grade_record("aqua", rec, str(raw_ans), "eval")
    est_tokens = g.number_of_nodes() * cfg["num_rounds"] * 600 + len(str(raw_ans)) // 3
    return float(acc), str(meta.get("Pred", "")), est_tokens


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp38_aqua_clean_roles"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_domain_config("aqua")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_MATH_ROLES}
    all_records, _ = load_benchmark("aqua")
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
        print(f"[EXP-38 AQuA] Reusing cached pool: {pool_path}", flush=True)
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
            tid = rec.get("id", rec.get("question_id", f"aqua_{idx}"))
            key = f"{tid}__c{c_idx}"
            if key in raw_cache:
                return
            g = build_chain_graph(CANDIDATE_CHAINS[c_idx], clean_roles_dict, role_emb_map)
            acc, pred, est_tok = await run_one_graph(cfg, rec, g, sem)
            async with lock:
                raw_cache[key] = {"tid": tid, "c_idx": c_idx, "acc": acc, "pred": pred, "tokens": est_tok}
                done_jobs += 1
                if done_jobs % 20 == 0 or done_jobs == total_jobs:
                    cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")
                    print(f"[EXP-38 AQuA TRAIN] Done: {done_jobs}/{total_jobs} | elapsed={time.time() - t0:.1f}s", flush=True)

        await asyncio.gather(*[eval_pair(i, r, c_idx) for i, r in enumerate(train_recs) for c_idx in range(len(CANDIDATE_CHAINS))])
        cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")

        for c_idx, chain in enumerate(CANDIDATE_CHAINS):
            hits = sum(1 for i, r in enumerate(train_recs) if raw_cache[f"{r.get('id', r.get('question_id', f'aqua_{i}'))}__c{c_idx}"]["acc"] >= 0.5)
            print(f"[EXP-38 AQuA TRAIN SLOT {c_idx}] {chain} -> {hits}/{len(train_recs)} ({hits/len(train_recs)*100:.2f}%)", flush=True)

        pool = {}
        for i, rec in enumerate(train_recs):
            tid = rec.get("id", rec.get("question_id", f"aqua_{i}"))
            emb = torch.tensor(sm.encode(format_task("aqua", rec)), device="cpu").float()
            cands = []
            for c_idx, chain in enumerate(CANDIDATE_CHAINS):
                g = build_chain_graph(chain, clean_roles_dict, role_emb_map)
                row = raw_cache[f"{tid}__c{c_idx}"]
                cands.append(GraphCandidate(task_id=tid, task_embedding=emb, graph=g, score=row["acc"], total_tokens=row["tokens"]))
            pool[tid] = cands
        torch.save(pool, pool_path)

    # Step 2: Train with exact EXP-18/36 unified hparams
    pos_cands, pref_pairs, pair_stats = build_preference_pairs(pool)
    print(f"[EXP-38 AQuA] pos_cands={len(pos_cands)}, pref_pairs={len(pref_pairs)}, stats={pair_stats}", flush=True)
    args_obj, data_stats = build_domain_args("aqua", out_dir, clean_roles_dict)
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
    torch.save(model.state_dict(), out_dir / "exp38_model.pth")

    # Step 3: Evaluate on 214 held-out tasks ([40:])
    per_task_path = out_dir / "aqua_eval_per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            existing[row["task_id"]] = row
        print(f"[EXP-38 AQuA EVAL] Resuming {len(existing)}/{len(eval_recs)}", flush=True)

    sampled_graphs: Dict[str, Tuple[nx.DiGraph, List[str]]] = {}
    combo_counter: Counter = Counter()
    size_counter: Counter = Counter()
    dup_tasks = 0
    for i, rec in enumerate(eval_recs):
        tid = rec.get("id", rec.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + i}"))
        emb = torch.tensor(sm.encode(format_task("aqua", rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = [g.nodes[n].get("role", "") for n in sorted(g.nodes())]
        combo_counter[tuple(roles)] += 1
        size_counter[len(roles)] += 1
        if len(roles) != len(set(roles)):
            dup_tasks += 1
        sampled_graphs[tid] = (g, roles)

    print(f"[EXP-38 AQuA EVAL] Sampled sizes={dict(size_counter)} | top combos={combo_counter.most_common(5)} | dups={dup_tasks}", flush=True)

    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)
    t_eval = time.time()

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec.get("id", rec.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + i}"))
        if tid in existing:
            return
        g, roles = sampled_graphs[tid]
        acc, pred, _ = await run_one_graph(cfg, rec, g, sem)
        row = {
            "task_id": tid,
            "gold": str(rec["answer"]).strip().upper(),
            "pred": pred,
            "acc": acc,
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_recs):
                ordered = [existing[r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}"))] for idx, r in enumerate(eval_recs) if r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}")) in existing]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                cur_hits = sum(1 for x in ordered if x["acc"] >= 0.5)
                print(
                    f"[EXP-38 AQuA EVAL] Done: {done_cnt}/{len(eval_recs)} | "
                    f"cur_acc={cur_hits/len(ordered)*100:.2f}% ({cur_hits}/{len(ordered)}) | elapsed={time.time() - t_eval:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_recs)])
    ordered_all = [existing[r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}"))] for idx, r in enumerate(eval_recs)]
    per_task_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
    summary = {
        "benchmark": "aqua",
        "train_tasks": TRAIN_POOL_SIZE,
        "clean_roles": CLEAN_MATH_ROLES,
        "total_heldout": len(ordered_all),
        "solved": hits,
        "accuracy": round(hits / max(len(ordered_all), 1) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "duplicate_role_tasks": dup_tasks,
        "size_dist": dict(size_counter),
        "top_combos": [{"roles": list(k), "count": v} for k, v in combo_counter.most_common(6)],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-38 AQuA] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
