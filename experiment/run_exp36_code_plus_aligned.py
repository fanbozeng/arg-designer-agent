"""EXP-36: Clean 5-role pool + Train-split EvalPlus Plus aligned preference pool (30 train tasks).

Fixes the 3 first-principles root causes discovered in EXP-33/35 forensic analysis:
1. Clean 5-role code space (matches Official Native ARG-Designer; removes Stupid/Normal Programmer).
2. Train-test verifier alignment: scores the 30 training tasks' ([0:30]) candidate graphs with
   official EvalPlus Plus (base + 80x edge-case tests), breaking the 97% Base reward saturation.
3. Exact EXP-18 unified hparams (use_struct_dec=True, sft=25, dpo=15, lr=1e-4, beta=0.15,
   lam_pop=0.05, node_loss_alpha=0.5, no_repeat_roles=True, seed=42).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import re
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
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark, prepend_prompt_imports
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo

CLEAN_CODE_ROLES = [
    "Project Manager",
    "Algorithm Designer",
    "Programming Expert",
    "Test Analyst",
    "Bug Fixer",
]

# 6 orthogonal unique-role candidate topologies (3 two-node + 3 three-node full pipelines)
CANDIDATE_CHAINS: List[List[str]] = [
    ["Algorithm Designer", "Programming Expert"],
    ["Programming Expert", "Bug Fixer"],
    ["Algorithm Designer", "Test Analyst"],
    ["Algorithm Designer", "Programming Expert", "Bug Fixer"],
    ["Algorithm Designer", "Programming Expert", "Test Analyst"],
    ["Project Manager", "Programming Expert", "Bug Fixer"],
]

TRAIN_POOL_SIZE = 30


def extract_python_code(raw: str, rec: Dict[str, Any], benchmark: str) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if benchmark == "humaneval_plus" and rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
        return rec["prompt"] + "\n" + code
    return prepend_prompt_imports(rec["prompt"], code)


def build_chain_graph(
    roles: List[str],
    clean_roles_dict: Dict[str, str],
    role_emb_map: Dict[str, np.ndarray],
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
    benchmark: str,
    cfg: Dict[str, Any],
    rec: Dict[str, Any],
    g: nx.DiGraph,
    sem: asyncio.Semaphore,
) -> Tuple[str, int]:
    task_text = format_task(benchmark, rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    sol = extract_python_code(str(raw_ans), rec, benchmark)
    # Approximate token cost proxy proportional to nodes * rounds + output length (race-free under async semaphore)
    est_tokens = g.number_of_nodes() * cfg["num_rounds"] * 600 + len(sol) // 3
    return sol, est_tokens


async def build_plus_aligned_pool(
    benchmark: str,
    ep_ds: str,
    cfg: Dict[str, Any],
    train_recs: List[Dict[str, Any]],
    clean_roles_dict: Dict[str, str],
    role_emb_map: Dict[str, np.ndarray],
    sm: SentenceTransformer,
    out_dir: Path,
) -> Dict[str, List[GraphCandidate]]:
    pool_path = out_dir / "enriched_pool.pt"
    if pool_path.exists():
        print(f"[EXP-36 {benchmark}] Reusing cached Plus-aligned pool: {pool_path}", flush=True)
        return torch.load(pool_path, map_location="cpu", weights_only=False)

    cache_path = out_dir / "train_raw_solutions.json"
    raw_cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    total_jobs = len(train_recs) * len(CANDIDATE_CHAINS)
    done_jobs = len(raw_cache)
    t0 = time.time()

    async def eval_pair(rec: Dict[str, Any], c_idx: int) -> None:
        nonlocal done_jobs
        key = f"{rec['task_id']}__c{c_idx}"
        if key in raw_cache:
            return
        g = build_chain_graph(CANDIDATE_CHAINS[c_idx], clean_roles_dict, role_emb_map)
        sol, est_tok = await run_one_graph(benchmark, cfg, rec, g, sem)
        async with lock:
            raw_cache[key] = {"task_id": rec["task_id"], "c_idx": c_idx, "solution": sol, "tokens": est_tok}
            done_jobs += 1
            if done_jobs % 20 == 0 or done_jobs == total_jobs:
                cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")
                print(
                    f"[EXP-36 {benchmark} TRAIN POOL] Generated: {done_jobs}/{total_jobs} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_pair(rec, c_idx) for rec in train_recs for c_idx in range(len(CANDIDATE_CHAINS))])
    cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")

    # Score all 6 candidate slots on the 30 train tasks via official EvalPlus Plus (0 API, strictly [0:30]!)
    slot_scores: Dict[Tuple[str, int], float] = {}
    for c_idx, chain in enumerate(CANDIDATE_CHAINS):
        sp = out_dir / f"train_slot_{c_idx}_samples.jsonl"
        rows = [{"task_id": rec["task_id"], "solution": raw_cache[f"{rec['task_id']}__c{c_idx}"]["solution"]} for rec in train_recs]
        sp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        ep_res = run_evalplus_cli(ep_ds, sp)
        eval_json = sp.with_name(sp.stem + "_padded_eval_results.json")
        eval_map = json.loads(eval_json.read_text(encoding="utf-8")).get("eval", {})
        for rec in train_recs:
            tid = rec["task_id"]
            v = eval_map.get(tid, [])
            passed_plus = bool(v and v[0].get("base_status") == "pass" and v[0].get("plus_status") == "pass")
            slot_scores[(tid, c_idx)] = 1.0 if passed_plus else 0.0
        print(
            f"[EXP-36 {benchmark} TRAIN SLOT {c_idx}] {chain} -> "
            f"Base={ep_res['base_acc']:.2f}% | Plus={ep_res['plus_acc']:.2f}% ({ep_res['plus_pass']}/{ep_res['total_heldout']})",
            flush=True,
        )

    pool: Dict[str, List[GraphCandidate]] = {}
    for rec in train_recs:
        tid = rec["task_id"]
        emb = torch.tensor(sm.encode(format_task(benchmark, rec)), device="cpu").float()
        cands: List[GraphCandidate] = []
        for c_idx, chain in enumerate(CANDIDATE_CHAINS):
            g = build_chain_graph(chain, clean_roles_dict, role_emb_map)
            sc = slot_scores[(tid, c_idx)]
            tok = raw_cache[f"{tid}__c{c_idx}"]["tokens"]
            cands.append(GraphCandidate(task_id=tid, task_embedding=emb, graph=g, score=sc, total_tokens=tok))
        pool[tid] = cands

    torch.save(pool, pool_path)
    return pool


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["humaneval_plus", "mbpp_plus"], default="humaneval_plus")
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    benchmark = args.benchmark
    ep_ds = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
    out_dir = REPO_ROOT / f"results/exp36_code_plus_aligned/{benchmark}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_domain_config(benchmark)
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    all_records, _ = load_benchmark(benchmark)
    train_recs = all_records[:TRAIN_POOL_SIZE]
    eval_recs = all_records[TRAIN_SPLIT_SIZE:]

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_emb_map = {r: torch.tensor(sm.encode(desc), dtype=torch.float32) for r, desc in clean_roles_dict.items()}
    emb_pkl = out_dir / "precomputed_role_embeddings.pkl"
    with emb_pkl.open("wb") as f:
        pickle.dump(role_emb_map, f)

    # Step 1: Build clean 5-role EvalPlus Plus-aligned preference pool on 30 train tasks
    pool = await build_plus_aligned_pool(benchmark, ep_ds, cfg, train_recs, clean_roles_dict, role_emb_map, sm, out_dir)
    pos_cands, pref_pairs, pair_stats = build_preference_pairs(pool)
    print(f"[EXP-36 {benchmark}] Built preference data: pos_cands={len(pos_cands)}, pref_pairs={len(pref_pairs)}, stats={pair_stats}", flush=True)

    # Step 2: Train ARGDesigner with exact EXP-18 unified hparams
    args_obj, data_stats = build_domain_args(benchmark, out_dir, clean_roles_dict)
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
    torch.save(model.state_dict(), out_dir / "exp36_model.pth")

    # Step 3: Evaluate on held-out test set ([40:]) with checkpointing & official EvalPlus Plus
    samples_path = out_dir / f"{benchmark}_eval_samples.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-36 {benchmark} EVAL] Resuming {len(existing)}/{len(eval_recs)} samples", flush=True)

    sampled_graphs: Dict[str, Any] = {}
    combo_counter: Counter = Counter()
    size_counter: Counter = Counter()
    dup_tasks = 0
    for rec in eval_recs:
        tid = rec["task_id"]
        emb = torch.tensor(sm.encode(format_task(benchmark, rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = tuple(g.nodes[n].get("role", "") for n in sorted(g.nodes()))
        combo_counter[roles] += 1
        size_counter[len(roles)] += 1
        if len(roles) != len(set(roles)):
            dup_tasks += 1
        sampled_graphs[tid] = g

    print(f"[EXP-36 {benchmark} EVAL] Sampled sizes={dict(size_counter)} | top combos={combo_counter.most_common(5)} | dups={dup_tasks}", flush=True)

    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)
    t_eval = time.time()

    async def eval_one(rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec["task_id"]
        if tid in existing:
            return
        sol, _ = await run_one_graph(benchmark, cfg, rec, sampled_graphs[tid], sem)
        async with lock:
            existing[tid] = {"task_id": tid, "solution": sol}
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_recs):
                ordered = [existing[r["task_id"]] for r in eval_recs if r["task_id"] in existing]
                samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
                print(f"[EXP-36 {benchmark} EVAL] Done: {done_cnt}/{len(eval_recs)} | elapsed={time.time() - t_eval:.1f}s", flush=True)

    await asyncio.gather(*[eval_one(r) for r in eval_recs])
    ordered_all = [existing[r["task_id"]] for r in eval_recs]
    samples_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")

    ep_res = run_evalplus_cli(ep_ds, samples_path)
    avg_nodes = round(sum(k * v for k, v in size_counter.items()) / max(len(eval_recs), 1), 2)
    summary = {
        "benchmark": benchmark,
        "train_tasks": TRAIN_POOL_SIZE,
        "clean_roles": CLEAN_CODE_ROLES,
        **ep_res,
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        "size_dist": dict(size_counter),
        "top_combos": [{"roles": list(k), "count": v} for k, v in combo_counter.most_common(6)],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-36] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
