"""EXP-49: DAG-DPO-ARG v2 on OlympiadBench Maths (30 train tasks + 160 held-out).

100% aligned with Work-1 (GDesigner/experiments/run_transfer_benchmarks.py):
- Dataset: GDesigner/datasets/new_benchmarks/olympiad_maths_en_200.jsonl ([0:30] train, [40:200] held-out).
- Prompt: verbatim MathCompPromptSet (AnalyzeAgent + FinalRefer, final simplified answer in \\boxed{...}).
- Grader: verbatim 3-layer math_exact_match (<answer> strip + LaTeX norm + MathJudger + SymPy).
- Model & Hparams: clean 5 math roles (same as EXP-38), EXP-18 unified hparams, qwen-flash, T=1.0,
  ENABLE_THINKING=false, max_tokens=4096, num_rounds=2, seed=42, no_repeat_roles=True.
"""

from __future__ import annotations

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
from mas_framework.prompt.mmlu_prompt_set import MMLUPromptSet, ROLE_DESCRIPTION as MMLU_ROLES
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, read_counters, reset_counters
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
DATASET_PATH = GDESIGNER_ROOT / "datasets/new_benchmarks/olympiad_maths_en_200.jsonl"


@PromptSetRegistry.register("math_comp")
class MathCompPromptSet(MMLUPromptSet):
    @staticmethod
    def get_constraint():
        return (
            "Solve the competition mathematics problem step by step. "
            "You may verify or critique peer agents' derivations. "
            "Put ONLY your final simplified answer inside \\boxed{...}."
        )

    @staticmethod
    def get_description(role):
        desc = MMLU_ROLES.get(role, "")
        return desc + (
            "\nSolve the competition mathematics problem carefully, verifying any peer agents' steps. "
            "Put ONLY your final simplified answer inside \\boxed{...}.\n"
        )

    @staticmethod
    def get_analyze_constraint(role):
        return MathCompPromptSet.get_description(role)

    @staticmethod
    def get_decision_constraint():
        return (
            "You are the final decision maker for a competition mathematics problem. "
            "Review all agents' derivations, check calculations carefully, and give the single final simplified answer "
            "inside \\boxed{...}."
        )

    @staticmethod
    def get_decision_few_shot():
        return ""

    def postprocess_answer(self, answer):
        return answer[0] if isinstance(answer, list) and answer else str(answer or "")


# ---------- Verbatim Work-1 3-layer OlympiadBench Math Grader ----------
def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def extract_math_answer(text: str) -> str:
    if not text:
        return ""
    boxed = extract_boxed(text)
    if boxed and "<answer>" not in boxed.lower():
        return boxed
    m = re.findall(r"(?:Final Answer|The answer is)\s*:?\s*\$?([^\n$]+)", text, flags=re.IGNORECASE)
    for cand in reversed(m):
        c = cand.strip().rstrip(".")
        if c and "<answer>" not in c.lower():
            return c
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else ""


def _norm_latex_math(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"^(?:final\s+answer|the\s+answer\s+is|answer)\s*[:：]?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*", "", s)
    s = s.replace("\\%", "%").replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    s = s.replace(",", "").replace(" ", "").strip("$").rstrip(".")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    return s


_OLYMPIAD_JUDGER = None


def _get_olympiad_judger():
    global _OLYMPIAD_JUDGER
    if _OLYMPIAD_JUDGER is None:
        try:
            jpath = "/Users/caobenhui/Documents/01工作/项目学习/OlympiadBench-main/inference/code"
            if os.path.isdir(jpath) and jpath not in sys.path:
                sys.path.insert(0, jpath)
            from math_judger import MathJudger
            _OLYMPIAD_JUDGER = MathJudger()
        except Exception:
            _OLYMPIAD_JUDGER = False
    return _OLYMPIAD_JUDGER or None


def math_exact_match(pred_raw: str, gold_raw: str) -> Tuple[float, str]:
    extracted = extract_math_answer(pred_raw)
    p = _norm_latex_math(extracted)
    g = _norm_latex_math(gold_raw)
    if not p:
        return 0.0, extracted
    if p.lower() == g.lower():
        return 1.0, extracted
    try:
        if abs(float(p) - float(g)) < 1e-6:
            return 1.0, extracted
    except Exception:
        pass
    judger = _get_olympiad_judger()
    if judger is not None:
        try:
            if judger.judge(gold_raw, extracted) or judger.judge(g, p):
                return 1.0, extracted
        except Exception:
            pass
    try:
        import sympy
        from sympy.parsing.latex import parse_latex
        e1 = parse_latex(extracted.replace("\\%", "").replace("^{\\circ}", "").replace("^\\circ", ""))
        e2 = parse_latex(gold_raw.replace("\\%", "").replace("^{\\circ}", "").replace("^\\circ", ""))
        if sympy.combsimp(sympy.simplify(e1 - e2)) == 0:
            return 1.0, extracted
    except Exception:
        pass
    return 0.0, extracted


def format_math_prompt(rec: Dict[str, Any]) -> str:
    return (
        f"Problem:\n{rec['problem']}\n\n"
        "Solve the problem step by step and put ONLY your final simplified answer inside \\boxed{...}."
    )


def build_chain_graph(
    roles: List[str],
    clean_roles_dict: Dict[str, str],
    role_emb_map: Dict[str, torch.Tensor],
) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles):
        g.add_node(i, role=r, description=clean_roles_dict[r], role_embedding=role_emb_map[r])
        if i > 0:
            g.add_edge(i - 1, i)
    return g


async def run_one_graph(
    rec: Dict[str, Any],
    g: nx.DiGraph,
    sem: asyncio.Semaphore,
    timeout_sec: int = 600,
) -> Tuple[float, str, int]:
    task_text = format_math_prompt(rec)
    pyg_data = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(domain="math_comp", llm_name="qwen-flash", decision_method="FinalRefer", pyg_data=pyg_data)
    async with sem:
        try:
            raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=timeout_sec)
            if isinstance(raw_ans, list):
                raw_ans = raw_ans[0] if raw_ans else ""
        except Exception:
            raw_ans = ""
    acc, pred = math_exact_match(str(raw_ans), str(rec["answer"]))
    est_tokens = g.number_of_nodes() * 2 * 1200 + len(str(raw_ans)) // 3
    return float(acc), pred, est_tokens


async def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/exp49b_olympiad_maths_fixed")
    parser.add_argument("--seed-cache", type=str, default="results/exp49_olympiad_maths/train_cache.json")
    parser.add_argument("--timeout", type=int, default=600)
    cli_args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "4096"

    out_dir = REPO_ROOT / cli_args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_recs = all_records[:TRAIN_POOL_SIZE]
    eval_recs = all_records[TRAIN_SPLIT_SIZE:]
    gold_by_tid = {str(r.get("id", f"olympiad_{i}")): str(r["answer"]) for i, r in enumerate(train_recs)}

    clean_roles_dict = {r: MMLU_ROLES[r] for r in CLEAN_MATH_ROLES}
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_emb_map = {r: torch.tensor(sm.encode(desc), dtype=torch.float32) for r, desc in clean_roles_dict.items()}
    with (out_dir / "precomputed_role_embeddings.pkl").open("wb") as f:
        pickle.dump(role_emb_map, f)

    # Step 1: Build clean 5-role preference pool on 30 train tasks (reusing non-empty cached slots re-scored with real MathJudger)
    pool_path = out_dir / "enriched_pool.pt"
    if pool_path.exists():
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        print(f"[EXP-49B Olympiad] Reusing cached pool: {pool_path}", flush=True)
    else:
        cache_path = out_dir / "train_cache.json"
        raw_cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        seed_cache_path = REPO_ROOT / cli_args.seed_cache
        if not raw_cache and seed_cache_path.exists():
            old_cache = json.loads(seed_cache_path.read_text(encoding="utf-8"))
            reused = 0
            for k, v in old_cache.items():
                if v.get("pred"):
                    tid = str(v["tid"])
                    acc_new, _ = math_exact_match("\\boxed{" + str(v["pred"]) + "}", gold_by_tid[tid])
                    raw_cache[k] = {**v, "acc": float(acc_new)}
                    reused += 1
            print(f"[EXP-49B Olympiad] Reused & re-scored {reused}/180 non-empty train candidates (0 API)", flush=True)

        sem = asyncio.Semaphore(12)
        lock = asyncio.Lock()
        total_jobs = len(train_recs) * len(CANDIDATE_CHAINS)
        done_jobs = len(raw_cache)
        t0 = time.time()

        async def eval_pair(idx: int, rec: Dict[str, Any], c_idx: int) -> None:
            nonlocal done_jobs
            tid = str(rec.get("id", f"olympiad_{idx}"))
            key = f"{tid}__c{c_idx}"
            if key in raw_cache and raw_cache[key].get("pred"):
                return
            g = build_chain_graph(CANDIDATE_CHAINS[c_idx], clean_roles_dict, role_emb_map)
            acc, pred, est_tok = await run_one_graph(rec, g, sem, timeout_sec=cli_args.timeout)
            async with lock:
                raw_cache[key] = {"tid": tid, "c_idx": c_idx, "acc": acc, "pred": pred, "tokens": est_tok}
                done_jobs += 1
                if done_jobs % 10 == 0 or done_jobs == total_jobs:
                    cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")
                    print(f"[EXP-49B Olympiad TRAIN] Done: {done_jobs}/{total_jobs} | elapsed={time.time() - t0:.1f}s", flush=True)

        await asyncio.gather(*[eval_pair(i, r, c_idx) for i, r in enumerate(train_recs) for c_idx in range(len(CANDIDATE_CHAINS))])
        cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False), encoding="utf-8")

        for c_idx, chain in enumerate(CANDIDATE_CHAINS):
            hits = sum(1 for i, r in enumerate(train_recs) if raw_cache[f"{r.get('id', f'olympiad_{i}')}__c{c_idx}"]["acc"] >= 0.5)
            print(f"[EXP-49 Olympiad TRAIN SLOT {c_idx}] {chain} -> {hits}/{len(train_recs)} ({hits/len(train_recs)*100:.2f}%)", flush=True)

        pool = {}
        for i, rec in enumerate(train_recs):
            tid = str(rec.get("id", f"olympiad_{i}"))
            emb = torch.tensor(sm.encode(format_math_prompt(rec)), device="cpu").float()
            cands = []
            for c_idx, chain in enumerate(CANDIDATE_CHAINS):
                g = build_chain_graph(chain, clean_roles_dict, role_emb_map)
                row = raw_cache[f"{tid}__c{c_idx}"]
                cands.append(GraphCandidate(task_id=tid, task_embedding=emb, graph=g, score=row["acc"], total_tokens=row["tokens"]))
            pool[tid] = cands
        torch.save(pool, pool_path)

    # Step 2: Train with exact EXP-18/36/38 unified hparams
    pos_cands, pref_pairs, pair_stats = build_preference_pairs(pool)
    print(f"[EXP-49 Olympiad] pos_cands={len(pos_cands)}, pref_pairs={len(pref_pairs)}, stats={pair_stats}", flush=True)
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
    torch.save(model.state_dict(), out_dir / "exp49_model.pth")

    # Step 3: Evaluate on 160 held-out tasks ([40:200])
    per_task_path = out_dir / "olympiad_eval_per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            existing[row["task_id"]] = row
        print(f"[EXP-49 Olympiad EVAL] Resuming {len(existing)}/{len(eval_recs)}", flush=True)

    sampled_graphs: Dict[str, Tuple[nx.DiGraph, List[str]]] = {}
    combo_counter: Counter = Counter()
    size_counter: Counter = Counter()
    dup_tasks = 0
    for i, rec in enumerate(eval_recs):
        tid = str(rec.get("id", f"olympiad_{TRAIN_SPLIT_SIZE + i}"))
        emb = torch.tensor(sm.encode(format_math_prompt(rec)), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = [g.nodes[n].get("role", "") for n in sorted(g.nodes())]
        combo_counter[tuple(roles)] += 1
        size_counter[len(roles)] += 1
        if len(roles) != len(set(roles)):
            dup_tasks += 1
        sampled_graphs[tid] = (g, roles)

    print(f"[EXP-49 Olympiad EVAL] Sampled sizes={dict(size_counter)} | top combos={combo_counter.most_common(5)} | dups={dup_tasks}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(12)
    lock = asyncio.Lock()
    done_cnt = len(existing)
    t_eval = time.time()

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("id", f"olympiad_{TRAIN_SPLIT_SIZE + i}"))
        if tid in existing:
            return
        g, roles = sampled_graphs[tid]
        acc, pred, _ = await run_one_graph(rec, g, sem, timeout_sec=cli_args.timeout)
        row = {
            "task_id": tid,
            "gold": str(rec["answer"]),
            "pred": pred,
            "acc": acc,
            "subfield": rec.get("subfield", ""),
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_recs):
                ordered = [existing[str(r.get("id", f"olympiad_{TRAIN_SPLIT_SIZE + idx}"))] for idx, r in enumerate(eval_recs) if str(r.get("id", f"olympiad_{TRAIN_SPLIT_SIZE + idx}")) in existing]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                cur_acc = float(np.mean([x["acc"] for x in ordered])) * 100.0
                c_now = read_counters()
                print(
                    f"[EXP-49 Olympiad EVAL] Done: {done_cnt}/{len(eval_recs)} | "
                    f"acc={cur_acc:.2f}% ({sum(1 for x in ordered if x['acc']>=0.5)}/{len(ordered)}) | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t_eval:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_recs)])
    counters = read_counters()
    ordered_all = [existing[str(r.get("id", f"olympiad_{TRAIN_SPLIT_SIZE + idx}"))] for idx, r in enumerate(eval_recs)]
    per_task_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
    summary = {
        "benchmark": "olympiad_maths",
        "train_tasks": TRAIN_POOL_SIZE,
        "clean_roles": CLEAN_MATH_ROLES,
        "total_heldout": len(ordered_all),
        "solved": hits,
        "accuracy": round(hits / max(len(ordered_all), 1) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "duplicate_role_tasks": dup_tasks,
        "size_dist": dict(size_counter),
        "top_combos": [{"roles": list(k), "count": v} for k, v in combo_counter.most_common(6)],
        **counters,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-49 Olympiad] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
