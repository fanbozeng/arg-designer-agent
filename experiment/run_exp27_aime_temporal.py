"""EXP-27: Temporal Split Math Competition Eval (Train: AIME 2024 -> Eval: AIME 2025 & AIME 2026).

Strictly compares Official Native ARG-Designer vs DAG-DPO-ARG v2 (EXP-18) on the exact same
30 AIME 2024 training tasks, then evaluates both on AIME 2025 (30) and AIME 2026 (30).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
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
from experiment.run_exp18_humaneval_pilot import nx_from_chain_roles, semantic_top_roles
from experiment.run_exp26_aime2025_zero_shot import eval_aime, extract_aime_int
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, set_random_seed, train_dag_dpo


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_template_graph(template: str, role_names: List[str], roles_dict: Dict[str, str], task_emb: torch.Tensor, role_embs: Dict[str, Any]) -> nx.DiGraph:
    if template == "Chain-2":
        return nx_from_chain_roles(role_names[:2], roles_dict, task_emb, role_embs)
    if template == "Chain-3":
        return nx_from_chain_roles(role_names[:3], roles_dict, task_emb, role_embs)
    if template == "Star-4":
        g = nx_from_chain_roles(role_names[:4], roles_dict, task_emb, role_embs)
        g.clear_edges()
        for i in range(3):
            g.add_edge(i, 3)
        return g
    # FullConnected-5
    g = nx_from_chain_roles(role_names[:5], roles_dict, task_emb, role_embs)
    g.clear_edges()
    for i in range(5):
        for j in range(i + 1, 5):
            g.add_edge(i, j)
    return g


async def score_aime_graph(rec: Dict[str, Any], g: nx.DiGraph, sem: asyncio.Semaphore) -> float:
    q = rec["question"]
    gold = str(rec["answer"]).strip().lstrip("0") or "0"
    prompt_task = f"{q}\nPlease reason step by step and put your final integer answer in \\boxed{{}}."
    pyg_data = convert_to_pyg_graph(g, prompt_task)
    tg = TestGraph(domain="hotpotqa", llm_name="qwen-flash", decision_method="FinalRefer", pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": prompt_task}, 2), timeout=180)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    pred = extract_aime_int(str(raw_ans))
    return 1.0 if pred == gold else 0.0


async def collect_aime24_pools(
    train_records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    args_obj: Any,
    data_stats: Dict[str, Any],
    sm: SentenceTransformer,
    out_dir: Path,
) -> Tuple[Dict[str, List[GraphCandidate]], Dict[str, List[GraphCandidate]]]:
    off_cache = out_dir / "aime24_official_pool.pt"
    enr_cache = out_dir / "aime24_exp18_enriched_pool.pt"

    if off_cache.exists() and enr_cache.exists():
        print("[EXP-27] Loading cached AIME 2024 official & enriched pools...", flush=True)
        return (
            torch.load(off_cache, map_location="cpu", weights_only=False),
            torch.load(enr_cache, map_location="cpu", weights_only=False),
        )

    set_random_seed(42)
    tmp_m = make_model(args_obj, data_stats)
    role_embs = tmp_m.precomputed_embeddings
    role_names = list(cfg["roles_dict"].keys())
    sem = asyncio.Semaphore(6)

    # 1) Official native cold-start templates (Chain-3, Star-4, FullConnected-5) + Chain-2 for EXP-18 base
    base_cache = out_dir / "aime24_base_templates.pt"
    if base_cache.exists():
        base_pool = torch.load(base_cache, map_location="cpu", weights_only=False)
    else:
        print("[EXP-27] Collecting AIME 2024 base template graphs (30 tasks x 4 templates)...", flush=True)
        base_pool: Dict[str, Dict[str, GraphCandidate]] = {}
        done = 0

        async def collect_one(rec: Dict[str, Any]) -> Tuple[str, Dict[str, GraphCandidate]]:
            nonlocal done
            tid = str(rec["id"])
            prompt_task = f"{rec['question']}\nPlease reason step by step and put your final integer answer in \\boxed{{}}."
            t_emb = torch.tensor(sm.encode(prompt_task), device="cpu").float()
            out_map: Dict[str, GraphCandidate] = {}
            for tpl in ("Chain-2", "Chain-3", "Star-4", "FullConnected-5"):
                g = build_template_graph(tpl, role_names, cfg["roles_dict"], t_emb, role_embs)
                acc = await score_aime_graph(rec, g, sem)
                out_map[tpl] = GraphCandidate(task_id=tid, graph=g, task_embedding=t_emb, score=acc, total_tokens=g.number_of_nodes() * 1000)
            done += 1
            if done % 10 == 0 or done == len(train_records):
                print(f"[EXP-27 Base Templates] Progress: {done}/{len(train_records)}", flush=True)
            return tid, out_map

        pairs = await asyncio.gather(*[collect_one(r) for r in train_records])
        base_pool = {tid: mp for tid, mp in pairs}
        torch.save(base_pool, base_cache)

    off_pool: Dict[str, List[GraphCandidate]] = {
        tid: [mp["Chain-3"], mp["Star-4"], mp["FullConnected-5"]] for tid, mp in base_pool.items()
    }
    torch.save(off_pool, off_cache)

    exp18_base: Dict[str, List[GraphCandidate]] = {
        tid: [mp["Chain-2"], mp["Chain-3"], mp["Star-4"]] for tid, mp in base_pool.items()
    }

    if enr_cache.exists():
        enr_pool = torch.load(enr_cache, map_location="cpu", weights_only=False)
    else:
        print("[EXP-27] Enriching AIME 2024 pool for EXP-18 (+2 semantic + 3 multi-temp unique-role graphs)...", flush=True)
        set_random_seed(42)
        sft_m = make_model(args_obj, data_stats)
        pos_b, pairs_b, _ = build_preference_pairs(exp18_base)
        train_dag_dpo(sft_m, pos_b, pairs_b, sft_epochs=25, dpo_epochs=0, lr_sft=1e-4, seed=42)
        sft_m.eval()

        done_e = 0

        async def enrich_one(rec: Dict[str, Any]) -> Tuple[str, List[GraphCandidate]]:
            nonlocal done_e
            tid = str(rec["id"])
            existing = list(exp18_base[tid])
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
                acc = await score_aime_graph(rec, g, sem)
                new_cands.append(GraphCandidate(task_id=tid, graph=g, task_embedding=t_emb, score=acc, total_tokens=g.number_of_nodes() * 1000))
            done_e += 1
            if done_e % 10 == 0 or done_e == len(train_records):
                print(f"[EXP-27 Enrich AIME24] Progress: {done_e}/{len(train_records)}", flush=True)
            return tid, existing + new_cands

        enr_pairs = await asyncio.gather(*[enrich_one(r) for r in train_records])
        enr_pool = {tid: cands for tid, cands in enr_pairs}
        torch.save(enr_pool, enr_cache)

    return off_pool, enr_pool


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "8192"

    out_dir = REPO_ROOT / "results/exp27_aime_temporal"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_domain_config("aqua")
    data_dir = REPO_ROOT / "results/pilot_dag_dpo_aqua"
    args_obj, data_stats = build_domain_args("aqua", data_dir, cfg["roles_dict"])
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    train24 = load_jsonl(REPO_ROOT / "datasets/math_hard/aime2024.jsonl")
    eval25 = load_jsonl(REPO_ROOT / "datasets/math_hard/aime2025.jsonl")
    eval26 = load_jsonl(REPO_ROOT / "datasets/math_hard/aime2026.jsonl")

    off_pool, enr_pool = await collect_aime24_pools(train24, cfg, args_obj, data_stats, sm, out_dir)

    # Train Official Native ARG-Designer (1D GRU, SFT-only on Chain-3/Star-4/FullConnected-5)
    off_args, _ = build_domain_args("aqua", data_dir, cfg["roles_dict"])
    off_args.use_struct_dec = False
    off_args.node_loss_alpha = 0.2
    pos_off = [c for cands in off_pool.values() for c in cands if c.score >= 0.5]
    if not pos_off:
        pos_off = [max(cands, key=lambda c: c.score) for cands in off_pool.values()]
    set_random_seed(42)
    off_model = make_model(off_args, data_stats)
    train_dag_dpo(off_model, pos_off, [], sft_epochs=40, dpo_epochs=0, lr_sft=1e-4, seed=42)
    off_model.eval()

    # Train EXP-18 (Full v2)
    pos_enr, pairs_enr, _ = build_preference_pairs(enr_pool)
    set_random_seed(42)
    exp18_model = make_model(args_obj, data_stats)
    train_dag_dpo(
        exp18_model,
        pos_enr,
        pairs_enr,
        sft_epochs=25,
        dpo_epochs=15,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    exp18_model.eval()

    summary: Dict[str, Any] = {}
    for split_name, records in (("aime2025", eval25), ("aime2026", eval26)):
        summary[split_name] = {}
        for tag, model, no_rep in (("official_native", off_model, False), ("exp18_v2", exp18_model, True)):
            meta_p = out_dir / f"{split_name}_{tag}_summary.json"
            if meta_p.exists():
                summary[split_name][tag] = json.loads(meta_p.read_text(encoding="utf-8"))
            else:
                res = await eval_aime(f"{split_name}_{tag}", model, no_rep, sm, records, out_dir / f"{split_name}_{tag}_per_task.json")
                meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                summary[split_name][tag] = res

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-27] TEMPORAL AIME SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
