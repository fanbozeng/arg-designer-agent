"""EXP-28: 100% From-Scratch Retrain & Re-Eval of HotpotQA (160) & AQuA (214).

Does NOT reuse any old cold_start_pool.pt or enriched_pool.pt.
Saves all artifacts exclusively under results/exp28_from_scratch/<domain>/ (zero overwrite).
Supports fine-grained checkpointing (base_pool -> enriched_pool -> every 10 eval tasks)
and live progress logging (flush=True).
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

from experiment.run_exp18_domain_pilot import build_domain_args, make_model, score_domain_graph
from experiment.run_exp18_humaneval_pilot import nx_from_chain_roles, semantic_top_roles
from experiment.run_exp27_aime_temporal import build_template_graph
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo


async def collect_from_scratch_pool(
    benchmark: str,
    cfg: Dict[str, Any],
    train_data: Sequence[Dict[str, Any]],
    args_obj: Any,
    data_stats: Dict[str, Any],
    sm: SentenceTransformer,
    dom_dir: Path,
) -> Dict[str, List[GraphCandidate]]:
    enr_path = dom_dir / "enriched_pool.pt"
    if enr_path.exists():
        print(f"[EXP-28 {benchmark}] Resuming from cached fresh enriched_pool.pt", flush=True)
        return torch.load(enr_path, map_location="cpu", weights_only=False)

    set_random_seed(42)
    tmp_m = make_model(args_obj, data_stats)
    role_embs = tmp_m.precomputed_embeddings
    role_names = list(cfg["roles_dict"].keys())
    sem = asyncio.Semaphore(6)

    base_path = dom_dir / "base_pool.pt"
    if base_path.exists():
        print(f"[EXP-28 {benchmark}] Resuming from cached fresh base_pool.pt", flush=True)
        base_pool = torch.load(base_path, map_location="cpu", weights_only=False)
    else:
        print(f"[EXP-28 {benchmark}] Step 1: Collecting fresh 3-template base pool (30 tasks x 3)...", flush=True)
        done_b = 0

        async def collect_one_base(idx: int, rec: Dict[str, Any]) -> Tuple[str, List[GraphCandidate]]:
            nonlocal done_b
            tid = rec.get("task_id", f"{benchmark}_{idx}")
            task_text = format_task(benchmark, rec)
            t_emb = torch.tensor(sm.encode(task_text), device="cpu").float()
            cands: List[GraphCandidate] = []
            for tpl in ("Chain-2", "Chain-3", "Star-4"):
                g = build_template_graph(tpl, role_names, cfg["roles_dict"], t_emb, role_embs)
                async with sem:
                    acc, rew, tok = await score_domain_graph(benchmark, cfg, rec, g, llm_name="qwen-flash")
                sc = rew if benchmark == "hotpotqa" else acc
                cands.append(GraphCandidate(task_id=tid, graph=g, task_embedding=t_emb, score=sc, total_tokens=tok))
            done_b += 1
            if done_b % 10 == 0 or done_b == len(train_data):
                print(f"[EXP-28 {benchmark} Base] Progress: {done_b}/{len(train_data)}", flush=True)
            return tid, cands

        pairs_b = await asyncio.gather(*[collect_one_base(i, r) for i, r in enumerate(train_data)])
        base_pool = {tid: cs for tid, cs in pairs_b}
        torch.save(base_pool, base_path)

    print(f"[EXP-28 {benchmark}] Step 2: Enriching fresh pool (+2 semantic + 3 multi-temp unique-role graphs)...", flush=True)
    set_random_seed(42)
    sft_m = make_model(args_obj, data_stats)
    pos_b, pref_b, _ = build_preference_pairs(base_pool)
    train_dag_dpo(sft_m, pos_b, pref_b, sft_epochs=25, dpo_epochs=0, lr_sft=1e-4, seed=42)
    sft_m.eval()

    done_e = 0
    tids = list(base_pool.keys())

    async def enrich_one(idx: int, tid: str) -> Tuple[str, List[GraphCandidate]]:
        nonlocal done_e
        rec = train_data[idx]
        existing = list(base_pool[tid])
        t_emb = existing[0].task_embedding
        seen = {tuple(c.graph.nodes[n]["role"] for n in sorted(c.graph.nodes())) for c in existing}
        new_gs: List[nx.DiGraph] = []

        for k in (2, 3):
            r_top = semantic_top_roles(t_emb, role_embs, k)
            if tuple(r_top) not in seen:
                seen.add(tuple(r_top))
                new_gs.append(nx_from_chain_roles(r_top, cfg["roles_dict"], t_emb, role_embs))

        for temp in (0.8, 1.1, 1.4):
            for _ in range(5):
                gs = sft_m.sample(num_samples=1, batch_size=1, task_embedding=t_emb, no_repeat_roles=True, temperature=temp)
                if gs and gs[0].number_of_nodes() >= 2:
                    rt = tuple(gs[0].nodes[n]["role"] for n in sorted(gs[0].nodes()))
                    if len(rt) == len(set(rt)) and rt not in seen:
                        seen.add(rt)
                        new_gs.append(gs[0])
                        break

        new_cands: List[GraphCandidate] = []
        for g in new_gs:
            async with sem:
                acc, rew, tok = await score_domain_graph(benchmark, cfg, rec, g, llm_name="qwen-flash")
            sc = rew if benchmark == "hotpotqa" else acc
            new_cands.append(GraphCandidate(task_id=tid, graph=g, task_embedding=t_emb, score=sc, total_tokens=tok))

        done_e += 1
        if done_e % 10 == 0 or done_e == len(tids):
            print(f"[EXP-28 {benchmark} Enrich] Progress: {done_e}/{len(tids)}", flush=True)
        return tid, existing + new_cands

    enr_pairs = await asyncio.gather(*[enrich_one(i, tid) for i, tid in enumerate(tids)])
    enr_pool = {tid: cs for tid, cs in enr_pairs}
    torch.save(enr_pool, enr_path)
    return enr_pool


async def eval_with_checkpoints(
    benchmark: str,
    cfg: Dict[str, Any],
    model: Any,
    eval_data: Sequence[Dict[str, Any]],
    sm: SentenceTransformer,
    out_json: Path,
) -> Dict[str, Any]:
    model.eval()
    existing_by_tid: Dict[str, Dict[str, Any]] = {}
    if out_json.exists():
        for r in json.loads(out_json.read_text(encoding="utf-8")):
            existing_by_tid[str(r["task_id"])] = r
        print(f"[EXP-28 {benchmark} Eval] Resuming with {len(existing_by_tid)}/{len(eval_data)} completed tasks", flush=True)

    sem = asyncio.Semaphore(6)
    lock = asyncio.Lock()
    done_cnt = len(existing_by_tid)

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt
        tid = str(rec.get("task_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}"))
        if tid in existing_by_tid:
            return existing_by_tid[tid]
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = [g.nodes[n]["role"] for n in sorted(g.nodes())]
        async with sem:
            acc, rew, tok = await score_domain_graph(benchmark, cfg, rec, g, llm_name="qwen-flash")
        row = {
            "task_id": tid,
            "acc": acc,
            "reward": rew,
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
            "tokens": tok,
        }
        async with lock:
            existing_by_tid[tid] = row
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(eval_data):
                out_json.write_text(json.dumps(list(existing_by_tid.values()), indent=2, ensure_ascii=False), encoding="utf-8")
                cur_em = np.mean([r["acc"] for r in existing_by_tid.values()]) * 100.0
                cur_f1 = np.mean([r["reward"] for r in existing_by_tid.values()]) * 100.0
                print(f"[EXP-28 {benchmark} Eval] Progress: {done_cnt}/{len(eval_data)} | EM/Acc={cur_em:.2f}% | F1={cur_f1:.2f}%", flush=True)
        return row

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "benchmark": benchmark,
        "accuracy_em": float(np.mean([r["acc"] for r in results])) * 100.0,
        "reward_f1": float(np.mean([r["reward"] for r in results])) * 100.0,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": float(np.mean([r["num_nodes"] for r in results])),
        "duplicate_role_tasks": sum(1 for r in results if r["has_duplicate_roles"]),
        "top_role_combos": [[list(k), v] for k, v in Counter(tuple(r["roles"]) for r in results).most_common(5)],
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["hotpotqa", "aqua"])
    args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    root_out = REPO_ROOT / "results/exp28_from_scratch"
    root_out.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    all_summaries: Dict[str, Any] = {}

    for b in args.benchmarks:
        dom_dir = root_out / b
        dom_dir.mkdir(parents=True, exist_ok=True)
        cfg = get_domain_config(b)
        all_records, _ = load_benchmark(b)
        train_data = all_records[:TRAIN_SPLIT_SIZE]
        eval_data = all_records[TRAIN_SPLIT_SIZE:]
        data_dir = REPO_ROOT / f"results/pilot_dag_dpo_{b}"
        args_obj, data_stats = build_domain_args(b, data_dir, cfg["roles_dict"])

        enr_pool = await collect_from_scratch_pool(b, cfg, train_data, args_obj, data_stats, sm, dom_dir)
        pos_cands, pref_pairs, _ = build_preference_pairs(enr_pool)
        print(f"[EXP-28 {b}] Step 3: Training fresh EXP-18 model on {len(pref_pairs)} pairs...", flush=True)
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
        res = await eval_with_checkpoints(b, cfg, model, eval_data, sm, dom_dir / f"{b}_per_task.json")
        (dom_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        all_summaries[b] = res
        (root_out / "summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EXP-28 {b}] DONE:", json.dumps(res, ensure_ascii=False), flush=True)

    print("[EXP-28] ALL FROM-SCRATCH RETRAINS COMPLETE.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
