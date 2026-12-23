#!/usr/bin/env python3
"""
EXP-79 (Work 2 - OrthoDAG): Complete Reviewer Defense Suite (P0 + P1 + P2)
Tasks:
  e1a : Native ARG-Designer + OrthoMask (no_repeat_roles=True) on all 5 domains (qwen-flash, 0 train API)
  e1b : Native ARG-Designer + OrthoMask on HumanEval+ with qwen-plus (0 train API)
  e4a : Same-budget fair baseline: Native ARG-Designer SFT on cached LexPref-Pool G_m^+ (all 5 domains, 0 train API)
  e4b : Native ARG-Designer on HotpotQA with unified clean 5-role pool (matches OrthoDAG Appendix A)
  e5  : MMLU-Pro (160) agent response logging + real semantic EffRank/N & max_cos (OrthoDAG vs. ARG-Designer vs. ARG+OrthoMask)
  e7  : Bal-GraphDPO internal ablations on HumanEval+ (edge_mean_norm vs alpha=0.5; vanilla_dpo vs DPOP-cDPO)
  e8b : MMLU-Pro (160) 3-Seed retrain stability (seed=43, 44 for OrthoDAG & native ARG-Designer)

All runs use exact existing evaluators, EvalPlus Strict Plus CLI for code domains,
HOTPOT EM format constraints for HotpotQA, zero test-set leakage, and auto-resume.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.args import Args
from experiment import process_dataset as gdata
from experiment.model import ARGDesigner
from experiment.train_ARGDesigner import train as train_arg_model
from experiment.train_dag_dpo import (
    GraphCandidate,
    GraphPreferencePair,
    build_preference_pairs,
    set_random_seed,
    train_dag_dpo,
)
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp23b_official_robustness import load_native_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
from experiment.run_exp38_aqua_clean_roles import CLEAN_MATH_ROLES
from experiment.run_exp54_hotpotqa_clean5_em_align import CLEAN_HOTPOT_ROLES
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    extract_choice_letter,
    extract_hotpot_answer,
    format_task,
    hotpot_f1_em,
    load_benchmark,
    prepend_prompt_imports,
    read_counters,
    reset_counters,
)

OUT_ROOT = REPO_ROOT / "results/exp79_work2"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
NUM_ROUNDS = 2
CONCURRENCY = 8

NATIVE_CKPTS = {
    "humaneval_plus": REPO_ROOT / "results/exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/model/best_model.pth",
    "mbpp_plus": REPO_ROOT / "results/exp01_recheck/mbpp_plus_orig/argdesigner_work_mbpp_plus_seed42/model/best_model.pth",
    "mmlu_pro": REPO_ROOT / "results/exp01_recheck/mmlu_pro_orig/argdesigner_work_mmlu_pro_seed42/model/best_model.pth",
    "aqua": REPO_ROOT / "results/exp01_recheck/aqua_orig/argdesigner_work_aqua_seed42/model/best_model.pth",
    "hotpotqa": REPO_ROOT / "results/5domain_baseline/argdesigner_work_hotpotqa_seed42/model/best_model.pth",
}

POOL_PATHS = {
    "humaneval_plus": REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus/enriched_pool.pt",
    "mbpp_plus": REPO_ROOT / "results/exp36_code_plus_aligned/mbpp_plus/enriched_pool.pt",
    "mmlu_pro": REPO_ROOT / "results/exp18_mmlu_pro/enriched_pool.pt",
    "aqua": REPO_ROOT / "results/exp38_aqua_clean_roles/enriched_pool.pt",
    "hotpotqa": REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align/enriched_pool.pt",
}


def get_clean_roles_dict(benchmark: str) -> Dict[str, str]:
    cfg = get_domain_config(benchmark)
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        return {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    if benchmark == "aqua":
        return {r: cfg["roles_dict"][r] for r in CLEAN_MATH_ROLES}
    if benchmark == "hotpotqa":
        return {r: cfg["roles_dict"][r] for r in CLEAN_HOTPOT_ROLES}
    return {k: v for k, v in cfg["roles_dict"].items() if k != "Fake"}


def load_native_model_safe(ckpt_path: Path) -> ARGDesigner:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_args = ckpt["args"]
    args_obj = SimpleNamespace(**raw_args) if isinstance(raw_args, dict) else raw_args
    args_obj.device = "cpu"
    cold_dir = ckpt_path.parents[1] / "cold_start"
    if cold_dir.exists():
        args_obj.data_dir = str(cold_dir)
        args_obj.experiment_path = str(ckpt_path.parent)
    data_stats = ckpt["data_statistics"]
    model = ARGDesigner(args=args_obj, data_statistics=data_stats).to("cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def load_orthodag_model(benchmark: str, sm: Optional[SentenceTransformer] = None):
    roles_dict = get_clean_roles_dict(benchmark)
    if benchmark == "mmlu_pro":
        from experiment.run_exp76b_unseen_role_injection import build_frozen_5role_mmlu_model
        if sm is None:
            sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        model, _, _ = build_frozen_5role_mmlu_model(sm)
        model.eval()
        return model
    if benchmark == "humaneval_plus":
        d = REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus"
        ckpt = d / "exp36_model.pth"
    elif benchmark == "mbpp_plus":
        d = REPO_ROOT / "results/exp36_code_plus_aligned/mbpp_plus"
        ckpt = d / "exp36_model.pth"
    elif benchmark == "aqua":
        d = REPO_ROOT / "results/exp38_aqua_clean_roles"
        ckpt = d / "exp38_model.pth"
    elif benchmark == "hotpotqa":
        d = REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align"
        ckpt = d / "exp54_model.pth"
    else:
        raise ValueError(benchmark)
    args_obj, data_stats = build_domain_args(benchmark, d, roles_dict)
    model = make_model(args_obj, data_stats)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def extract_code(benchmark: str, raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if benchmark == "humaneval_plus" and rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
        return rec["prompt"] + "\n" + code
    return prepend_prompt_imports(rec["prompt"], code)


def get_tid(rec: Dict[str, Any]) -> str:
    return str(rec.get("task_id") or rec.get("id") or rec.get("question_id") or rec.get("_id"))


def extract_worker_responses(tg: TestGraph) -> List[str]:
    resps: List[str] = []
    for nid, node in tg.nodes.items():
        if getattr(tg, "decision_node", None) is not None and nid == tg.decision_node.id:
            continue
        outs = getattr(node, "outputs", None)
        if not outs:
            continue
        if isinstance(outs, list):
            for o in outs:
                s = str(o).strip()
                if len(s) >= 15:
                    resps.append(s[:1000])
        else:
            s = str(outs).strip()
            if len(s) >= 15:
                resps.append(s[:1000])
    return resps


async def eval_model_on_benchmark(
    tag: str,
    benchmark: str,
    model: torch.nn.Module,
    sm: SentenceTransformer,
    out_dir: Path,
    *,
    llm_name: str = "qwen-flash",
    no_repeat_roles: bool = True,
    seed: int = 42,
    save_responses: bool = False,
    concurrency: int = CONCURRENCY,
    hotpot_constraints: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        print(f"[EXP-79 {tag}] Already complete, skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")

    set_random_seed(seed)
    sampled: Dict[str, Any] = {}
    for rec in eval_data:
        tid = get_tid(rec)
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=no_repeat_roles)[0]
        nodes = list(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled[tid] = (g, task_text, len(nodes), roles, len(roles) != len(set(roles)))

    per_task_path = out_dir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for obj in json.loads(per_task_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-79 {tag}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    pending = [r for r in eval_data if get_tid(r) not in existing]
    print(f"[EXP-79 {tag}] Running {len(pending)}/{len(eval_data)} tasks on {benchmark} (llm={llm_name}, no_repeat={no_repeat_roles}, seed={seed})", flush=True)

    resp_path = out_dir / "agent_responses.jsonl"
    existing_resp_ids = set()
    if save_responses and resp_path.exists():
        for ln in resp_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                existing_resp_ids.add(json.loads(ln)["task_id"])

    reset_counters()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    done_cnt = len(existing)
    new_resps: List[Dict[str, Any]] = []

    async def worker(rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = get_tid(rec)
        g, task_text, n_nodes, roles, has_dup = sampled[tid]
        async with sem:
            raw_ans = ""
            resps: List[str] = []
            try:
                pyg_data = convert_to_pyg_graph(g, task_text)
                tg = TestGraph(domain=cfg["domain"], llm_name=llm_name, decision_method=cfg["decision_method"], pyg_data=pyg_data)
                raw = await asyncio.wait_for(tg.arun({"task": task_text}, NUM_ROUNDS), timeout=120)
                raw_ans = str(raw[0] if isinstance(raw, list) else raw)
                if save_responses:
                    resps = extract_worker_responses(tg)
            except Exception as e:
                print(f"[EXP-79 {tag}] ERR {tid}: {str(e)[:100]}", flush=True)

            item: Dict[str, Any] = {
                "task_id": tid,
                "num_nodes": n_nodes,
                "roles": roles,
                "has_dup": has_dup,
            }
            if is_code:
                item["solution"] = extract_code(benchmark, raw_ans, rec)
            elif benchmark == "hotpotqa":
                pred = extract_hotpot_answer(raw_ans)
                em, f1 = hotpot_f1_em(pred, rec.get("answer", ""))
                item.update({"gold": rec.get("answer", ""), "pred": pred, "em": float(em), "f1": float(f1)})
            else:
                pred = extract_choice_letter(raw_ans)
                gold = str(rec.get("answer", "")).strip().upper()
                item.update({"gold": gold, "pred": pred, "acc": 1.0 if str(pred).strip().upper() == gold else 0.0})

            async with lock:
                existing[tid] = item
                if save_responses and tid not in existing_resp_ids:
                    new_resps.append({"task_id": tid, "roles": roles, "responses": resps})
                    existing_resp_ids.add(tid)
                done_cnt += 1
                if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                    ordered = [existing[get_tid(r)] for r in eval_data if get_tid(r) in existing]
                    per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                    if save_responses and new_resps:
                        with resp_path.open("a", encoding="utf-8") as f:
                            for nr in new_resps:
                                f.write(json.dumps(nr, ensure_ascii=False) + "\n")
                        new_resps.clear()
                    c = read_counters()
                    print(f"[EXP-79 {tag}] {done_cnt}/{len(eval_data)} | tok={int(c['total_tokens']):,} | api={int(c['api_calls'])} | {time.time()-t0:.1f}s", flush=True)

    await asyncio.gather(*(worker(r) for r in pending))

    ordered = [existing[get_tid(r)] for r in eval_data]
    per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    if save_responses and new_resps:
        with resp_path.open("a", encoding="utf-8") as f:
            for nr in new_resps:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")
        new_resps.clear()

    c = read_counters()
    avg_nodes = round(float(np.mean([x["num_nodes"] for x in ordered])), 3)
    dup_tasks = int(sum(1 for x in ordered if x["has_dup"]))

    summary: Dict[str, Any] = {
        "tag": tag,
        "benchmark": benchmark,
        "llm_name": llm_name,
        "no_repeat_roles": no_repeat_roles,
        "seed": seed,
        "total": len(ordered),
        "avg_nodes": avg_nodes,
        "duplicate_role_tasks": dup_tasks,
        "prompt_tokens": c["prompt_tokens"],
        "completion_tokens": c["completion_tokens"],
        "total_tokens": c["total_tokens"],
        "api_calls": c["api_calls"],
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if is_code:
        samples_path = out_dir / f"{benchmark}_samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as f:
            for x in ordered:
                f.write(json.dumps({"task_id": x["task_id"], "solution": x["solution"]}, ensure_ascii=False) + "\n")
        ds_name = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
        ep_res = run_evalplus_cli(ds_name, samples_path)
        eval_json = samples_path.with_name(samples_path.stem + "_padded_eval_results.json")
        if not eval_json.exists():
            cands = list(out_dir.glob("*eval_results*.json"))
            eval_json = cands[0] if cands else eval_json
        ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
        held_ids = {x["task_id"] for x in ordered}
        n_tot = len(held_ids)
        base_pass = sum(1 for tid in held_ids if ev_data["eval"][tid][0]["base_status"] == "pass")
        plus_pass = sum(1 for tid in held_ids if ev_data["eval"][tid][0]["plus_status"] == "pass")
        both_pass = sum(
            1 for tid in held_ids
            if ev_data["eval"][tid][0]["base_status"] == "pass" and ev_data["eval"][tid][0]["plus_status"] == "pass"
        )
        summary.update({
            "base_pass1": round(base_pass / n_tot * 100.0, 2),
            "plus_pass1": round(plus_pass / n_tot * 100.0, 2),
            "strict_plus_pass1": round(both_pass / n_tot * 100.0, 2),
            "base_correct": base_pass,
            "plus_correct": plus_pass,
            "strict_correct": both_pass,
        })
    elif benchmark == "hotpotqa":
        em_m = round(float(np.mean([x["em"] for x in ordered])) * 100.0, 2)
        f1_m = round(float(np.mean([x["f1"] for x in ordered])) * 100.0, 2)
        summary.update({"em": em_m, "f1": f1_m})
    else:
        acc_m = round(float(np.mean([x["acc"] for x in ordered])) * 100.0, 2)
        summary.update({"acc": acc_m, "correct": int(sum(x["acc"] for x in ordered))})

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-79 {tag} DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def train_native_arg_on_pos_candidates(benchmark: str, pos_candidates: Sequence[GraphCandidate], seed: int, out_dir: Path) -> ARGDesigner:
    """Train vanilla ARGDesigner (1D GRU, no TopoCov, no DPO) on the EXACT same LexPref-Pool G_m^+."""
    out_dir.mkdir(parents=True, exist_ok=True)
    roles_dict = get_clean_roles_dict(benchmark)
    args_obj, ds = build_domain_args(benchmark, out_dir, roles_dict)
    # Copy cached role embeddings if present so utils.py never hits unbound ROLE_DESCRIPTION
    import shutil
    src_emb = POOL_PATHS[benchmark].parent / "precomputed_role_embeddings.pkl"
    if not src_emb.exists() and benchmark == "mmlu_pro":
        src_emb = REPO_ROOT / "results/exp76b_unseen_roles/seen_work/precomputed_role_embeddings.pkl"
    dst_emb = out_dir / "precomputed_role_embeddings.pkl"
    if src_emb.exists() and not dst_emb.exists():
        shutil.copy2(src_emb, dst_emb)
    # Remove any graph referencing 'Fake' role for clean MMLU-Pro training
    if benchmark == "mmlu_pro":
        pos_candidates = [c for c in pos_candidates if all(c.graph.nodes[n].get("role") != "Fake" for n in c.graph.nodes())]
        valid_roles = sorted({r for r in roles_dict.keys() if r != "Fake"})
        args_obj.role_mapping = {r: i for i, r in enumerate(valid_roles)}
        args_obj.id_to_role = {i: r for i, r in enumerate(valid_roles)}
        args_obj.START_TOKEN_ID = len(valid_roles)
        args_obj.END_TOKEN_ID = len(valid_roles) + 1
        ds["num_node_labels"] = len(valid_roles) + 2
    args_obj.use_struct_prefix = False
    args_obj.use_ortho_proj = False
    args_obj.use_bidag_attn = False
    args_obj.device = "cpu"
    model = make_model(args_obj, ds)
    ckpt = out_dir / "model.pth"
    if not ckpt.exists():
        train_dag_dpo(
            model, pos_candidates, [],
            use_graph_dpo=False,
            sft_epochs=25, dpo_epochs=0,
            lr_sft=1e-4, batch_size=8, seed=seed,
        )
        torch.save(model.state_dict(), ckpt)
    else:
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    return model


def compute_semantic_effrank(resp_files: Dict[str, Path], sm: SentenceTransformer, out_json: Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for name, path in resp_files.items():
        if not path.exists():
            continue
        embs_all: List[str] = []
        slices: List[Tuple[int, int]] = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            resps = [r for r in obj.get("responses", []) if len(str(r).strip()) >= 15]
            if len(resps) < 2:
                continue
            s0 = len(embs_all)
            embs_all.extend(resps)
            slices.append((s0, len(embs_all)))
        if not embs_all:
            continue
        embs = sm.encode(embs_all, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        pw_mean, pw_max, eff_ranks, norm_er, counts = [], [], [], [], []
        for s0, s1 in slices:
            M = embs[s0:s1]
            m = M.shape[0]
            counts.append(m)
            sim = M @ M.T
            off = sim[np.triu_indices(m, k=1)]
            pw_mean.append(float(off.mean()))
            pw_max.append(float(off.max()))
            svals = np.linalg.svd(M, compute_uv=False)
            svals = svals[svals > 1e-12]
            p = svals / svals.sum()
            er = math.exp(-float(np.sum(p * np.log(p))))
            eff_ranks.append(er)
            norm_er.append(er / m)
        summary[name] = {
            "tasks_analyzed": len(slices),
            "avg_responses_per_task": round(float(np.mean(counts)), 2),
            "mean_pairwise_cosine_sim": round(float(np.mean(pw_mean)), 4),
            "max_pairwise_cosine_sim": round(float(np.mean(pw_max)), 4),
            "effective_rank": round(float(np.mean(eff_ranks)), 3),
            "orthogonality_efficiency_ratio": round(float(np.mean(norm_er)), 4),
        }
        print(f"[EXP-79 E5 {name}] {json.dumps(summary[name], ensure_ascii=False)}", flush=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["e1a", "e1b", "e5", "e4a", "e4b", "e7", "e8b"])
    args = parser.parse_args()

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    tasks = set(args.tasks)

    # E1a: Native ARG-Designer + OrthoMask (5 domains, qwen-flash, 0 train API)
    if "e1a" in tasks:
        for bm in ["humaneval_plus", "mbpp_plus", "mmlu_pro", "aqua", "hotpotqa"]:
            m = load_native_model_safe(NATIVE_CKPTS[bm])
            await eval_model_on_benchmark(
                f"e1a_arg_orthomask_{bm}", bm, m, sm,
                OUT_ROOT / "e1a_arg_orthomask" / bm,
                llm_name="qwen-flash", no_repeat_roles=True, seed=42,
                save_responses=(bm == "mmlu_pro"),
            )

    # E1b: Native ARG-Designer + OrthoMask on HumanEval+ with qwen-plus (0 train API)
    if "e1b" in tasks:
        m = load_native_model_safe(NATIVE_CKPTS["humaneval_plus"])
        await eval_model_on_benchmark(
            "e1b_arg_orthomask_he_qwenplus", "humaneval_plus", m, sm,
            OUT_ROOT / "e1b_arg_orthomask_qwenplus",
            llm_name="qwen-plus", no_repeat_roles=True, seed=42,
        )

    # E5: MMLU-Pro semantic EffRank/N (OrthoDAG vs. native ARG-Designer vs. ARG+OrthoMask)
    if "e5" in tasks:
        m_ortho = load_orthodag_model("mmlu_pro", sm=sm)
        await eval_model_on_benchmark(
            "e5_orthodag_mmlu_resp", "mmlu_pro", m_ortho, sm,
            OUT_ROOT / "e5_semantic_effrank" / "orthodag",
            llm_name="qwen-flash", no_repeat_roles=True, seed=42, save_responses=True,
        )
        m_arg = load_native_model_safe(NATIVE_CKPTS["mmlu_pro"])
        await eval_model_on_benchmark(
            "e5_arg_mmlu_resp", "mmlu_pro", m_arg, sm,
            OUT_ROOT / "e5_semantic_effrank" / "arg_native",
            llm_name="qwen-flash", no_repeat_roles=False, seed=42, save_responses=True,
        )
        compute_semantic_effrank(
            {
                "ARG-Designer (Native)": OUT_ROOT / "e5_semantic_effrank/arg_native/agent_responses.jsonl",
                "ARG-Designer + OrthoMask": OUT_ROOT / "e1a_arg_orthomask/mmlu_pro/agent_responses.jsonl",
                "OrthoDAG (Ours)": OUT_ROOT / "e5_semantic_effrank/orthodag/agent_responses.jsonl",
            },
            sm,
            OUT_ROOT / "e5_semantic_effrank/summary.json",
        )

    # E4a: Same-budget fair baseline — Native ARG-Designer SFT on LexPref-Pool G_m^+ (all 5 domains, 0 train API)
    if "e4a" in tasks:
        for bm in ["humaneval_plus", "mbpp_plus", "mmlu_pro", "aqua", "hotpotqa"]:
            pool = torch.load(POOL_PATHS[bm], map_location="cpu", weights_only=False)
            pos, _, _ = build_preference_pairs(pool)
            m = train_native_arg_on_pos_candidates(bm, pos, seed=42, out_dir=OUT_ROOT / "e4a_arg_lexpref_sft" / bm / "model")
            await eval_model_on_benchmark(
                f"e4a_arg_lexpref_sft_{bm}", bm, m, sm,
                OUT_ROOT / "e4a_arg_lexpref_sft" / bm,
                llm_name="qwen-flash", no_repeat_roles=False, seed=42,
            )

    # E4b: HotpotQA native ARG-Designer with unified clean 5-role pool (matches OrthoDAG Appendix A)
    if "e4b" in tasks:
        pool_h = torch.load(POOL_PATHS["hotpotqa"], map_location="cpu", weights_only=False)
        pos_h, _, _ = build_preference_pairs(pool_h)
        m_h = train_native_arg_on_pos_candidates("hotpotqa", pos_h, seed=42, out_dir=OUT_ROOT / "e4b_hotpot_5roles" / "model")
        await eval_model_on_benchmark(
            "e4b_hotpot_5roles_arg_nodedup", "hotpotqa", m_h, sm,
            OUT_ROOT / "e4b_hotpot_5roles",
            llm_name="qwen-flash", no_repeat_roles=False, seed=42, hotpot_constraints=True,
        )

    # E7: Bal-GraphDPO internal ablations on HumanEval+ (0 train API)
    if "e7" in tasks:
        roles_he = get_clean_roles_dict("humaneval_plus")
        pool_he = torch.load(POOL_PATHS["humaneval_plus"], map_location="cpu", weights_only=False)
        pos_he, pairs_he, _ = build_preference_pairs(pool_he)
        import shutil
        src_he = POOL_PATHS["humaneval_plus"].parent / "precomputed_role_embeddings.pkl"
        # 7a: Vanilla DPO (lam_pop=0, eps=0, alpha_mle=0)
        d7a = OUT_ROOT / "e7_baldpo_variants" / "vanilla_dpo"
        d7a.mkdir(parents=True, exist_ok=True)
        if src_he.exists() and not (d7a / "precomputed_role_embeddings.pkl").exists():
            shutil.copy2(src_he, d7a / "precomputed_role_embeddings.pkl")
        args_a, ds_a = build_domain_args("humaneval_plus", d7a, roles_he)
        ma = make_model(args_a, ds_a)
        ckpt_a = d7a / "model.pth"
        if not ckpt_a.exists():
            train_dag_dpo(ma, pos_he, pairs_he, use_graph_dpo=True, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15, lam_pop=0.0, label_smoothing=0.0, alpha_mle=0.0, batch_size=8, seed=42)
            torch.save(ma.state_dict(), ckpt_a)
        else:
            ma.load_state_dict(torch.load(ckpt_a, map_location="cpu", weights_only=False))
        ma.eval()
        await eval_model_on_benchmark("e7a_vanilla_dpo_he", "humaneval_plus", ma, sm, d7a, llm_name="qwen-flash", no_repeat_roles=True, seed=42)

        # 7b: Edge-heavy alpha=0.2 vs balanced alpha=0.5 (re-check exact alpha_dpo=0.2 scaling with DPOP-cDPO)
        d7b = OUT_ROOT / "e7_baldpo_variants" / "edge_norm_check"
        d7b.mkdir(parents=True, exist_ok=True)
        if src_he.exists() and not (d7b / "precomputed_role_embeddings.pkl").exists():
            shutil.copy2(src_he, d7b / "precomputed_role_embeddings.pkl")
        args_b, ds_b = build_domain_args("humaneval_plus", d7b, roles_he)
        args_b.edge_loss_weight = 0.8
        args_b.node_loss_weight = 0.2
        mb = make_model(args_b, ds_b)
        ckpt_b = d7b / "model.pth"
        if not ckpt_b.exists():
            train_dag_dpo(mb, pos_he, pairs_he, use_graph_dpo=True, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15, lam_pop=0.05, label_smoothing=0.05, alpha_mle=0.10, batch_size=8, seed=42)
            torch.save(mb.state_dict(), ckpt_b)
        else:
            mb.load_state_dict(torch.load(ckpt_b, map_location="cpu", weights_only=False))
        mb.eval()
        await eval_model_on_benchmark("e7b_edge_heavy_dpo_he", "humaneval_plus", mb, sm, d7b, llm_name="qwen-flash", no_repeat_roles=True, seed=42)

    # E8b: MMLU-Pro 3-Seed retrain stability (seed=43, 44; OrthoDAG & native ARG-Designer)
    if "e8b" in tasks:
        roles_m = get_clean_roles_dict("mmlu_pro")
        pool_m = torch.load(POOL_PATHS["mmlu_pro"], map_location="cpu", weights_only=False)
        pos_m, pairs_m, _ = build_preference_pairs(pool_m)
        pos_m = [c for c in pos_m if all(c.graph.nodes[n].get("role") != "Fake" for n in c.graph.nodes())]
        pairs_m = [p for p in pairs_m if all(p.pos_graph.nodes[n].get("role") != "Fake" for n in p.pos_graph.nodes()) and all(p.neg_graph.nodes[n].get("role") != "Fake" for n in p.neg_graph.nodes())]
        for seed in (43, 44):
            do = OUT_ROOT / "e8b_mmlu_3seed" / f"orthodag_seed{seed}"
            do.mkdir(parents=True, exist_ok=True)
            import shutil
            src_m = REPO_ROOT / "results/exp76b_unseen_roles/seen_work/precomputed_role_embeddings.pkl"
            if src_m.exists() and not (do / "precomputed_role_embeddings.pkl").exists():
                shutil.copy2(src_m, do / "precomputed_role_embeddings.pkl")
            ao, dso = build_domain_args("mmlu_pro", do, roles_m)
            mo = make_model(ao, dso)
            ck_o = do / "model.pth"
            if not ck_o.exists():
                train_dag_dpo(mo, pos_m, pairs_m, use_graph_dpo=True, sft_epochs=25, dpo_epochs=15, lr_sft=1e-4, lr_dpo=1e-4, beta=0.15, lam_pop=0.05, label_smoothing=0.05, alpha_mle=0.10, batch_size=8, seed=seed)
                torch.save(mo.state_dict(), ck_o)
            else:
                mo.load_state_dict(torch.load(ck_o, map_location="cpu", weights_only=False))
            mo.eval()
            await eval_model_on_benchmark(f"e8b_orthodag_mmlu_seed{seed}", "mmlu_pro", mo, sm, do, llm_name="qwen-flash", no_repeat_roles=True, seed=seed)

            da = OUT_ROOT / "e8b_mmlu_3seed" / f"arg_seed{seed}"
            ma = train_native_arg_on_pos_candidates("mmlu_pro", pos_m, seed=seed, out_dir=da / "model")
            await eval_model_on_benchmark(f"e8b_arg_mmlu_seed{seed}", "mmlu_pro", ma, sm, da, llm_name="qwen-flash", no_repeat_roles=False, seed=seed)

    print("\n=== ALL REQUESTED WORK-2 EXP-79 TASKS COMPLETED ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
