"""EXP-02 Stage A: Offline Stratified Prefix-Tree Collector (2,2,2,1,1) + Re-Execution Retention Check.

Strict guarantees (Frozen Spec v1.3 + EXP-02 alignment):
- TaskId-grouped 32 train / 8 val split (zero leakage across splits).
- Canonical-order single-pass execution with N=1 Solo Bypass and frontier-leaf-only aggregation.
- Exact per-graph token accounting (no shared global counter races under asyncio).
- Incremental JSONL persistence per task (crash-safe / resumable).
- Independent batch_id=2 re-execution on locked (G(tau_<t), G(tau*(a*))) pairs for val prefixes
  where Bellman strictly prefers expansion over STOP, with task-cluster bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from openai import AsyncOpenAI

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
elif (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=False)

from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES
from prefix_mu_arg.canonical import (
    CanonicalGraphKey,
    Trajectory,
    TrajectoryKey,
    canonicalize_dag,
    dag_topological_coords,
    mask_list_to_int,
    trajectory_to_edges,
)
from prefix_mu_arg.collector import build_mandatory_router_menu, plan_task_prefix_tree
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.executor import _canonical_edges_from_bits, select_frontier_leaves
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder
from prefix_mu_arg.prefix_tree import STOP_ACTION, NodeStatus, PrefixTree, bellman_backup

LETTERS = "ABCDEFGHIJ"


# ---------------------------------------------------------------------------
# Prompt formatting & grading (exact parity with run_unified_5benchmarks.py)
# ---------------------------------------------------------------------------
def format_task(benchmark: str, rec: Dict[str, Any]) -> str:
    if benchmark == "mmlu_pro":
        opts = "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(rec["options"]))
        return (
            f"Category: {rec.get('category', 'general')}\n"
            f"Question: {rec['question']}\n\nOptions:\n{opts}\n\n"
            "Reason step by step and end your final line with: The answer is X (where X is a single letter A-J)."
        )
    if benchmark == "hotpotqa":
        return (
            f"Reference Passages:\n{rec['context']}\n\nQuestion: {rec['question']}\n\n"
            "Reason step by step using the passages above, then end your final line with: Final Answer: <concise answer>"
        )
    raise ValueError(f"Unsupported pilot benchmark: {benchmark}")


def extract_choice_letter(text: str) -> str:
    if not text:
        return ""
    explicit = re.findall(
        r"(?:[Tt]he\s+(?:correct\s+)?answer\s+is|[Ff]inal\s+[Aa]nswer|[Aa]nswer)[*_]*\s*:?\s*[*_`\(\[]*([A-J])(?![a-zA-Z])(?![ \t]+[a-z])",
        text,
    )
    if explicit:
        return explicit[-1]
    boxed = re.findall(r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\}?\s*\}", text)
    if boxed:
        return boxed[-1]
    standalone = re.findall(r"\b([A-J])\b", text.strip())
    return standalone[-1] if standalone else ""


def _normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def hotpot_em_f1(pred: str, gold: str) -> Tuple[float, float]:
    np_s, ng_s = _normalize_answer(pred), _normalize_answer(gold)
    em = 1.0 if np_s == ng_s else 0.0
    if np_s in ("yes", "no", "noanswer") or ng_s in ("yes", "no", "noanswer"):
        return em, em
    pt, gt = np_s.split(), ng_s.split()
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    p, r = num_same / len(pt), num_same / len(gt)
    return em, 2 * p * r / (p + r)


def extract_hotpot_answer(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"(?:Final Answer[*_]*\s*:|The answer is[*_]*\s*:?)\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().splitlines()[0].strip().strip(".*`\"' ")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip(".*`\"' ") if lines else ""


def grade_answer(benchmark: str, rec: Dict[str, Any], ans_text: str) -> Dict[str, Any]:
    """Unified EXP-02 grading: HotpotQA uses score = 0.5*EM + 0.5*F1; MMLU-Pro uses Acc."""
    if benchmark == "mmlu_pro":
        pred = extract_choice_letter(ans_text)
        gold = str(rec["answer"]).strip().upper()
        acc = 1.0 if pred == gold else 0.0
        return {"score": acc, "acc": acc, "em": acc, "f1": acc, "pred": pred, "gold": gold}
    if benchmark == "hotpotqa":
        pred = extract_hotpot_answer(ans_text)
        gold = str(rec["answer"])
        em, f1 = hotpot_em_f1(pred, gold)
        return {"score": 0.5 * em + 0.5 * f1, "acc": em, "em": em, "f1": f1, "pred": pred, "gold": gold}
    raise ValueError(benchmark)


# ---------------------------------------------------------------------------
# Async LLM client & canonical single-pass frontier-leaf DAG execution
# ---------------------------------------------------------------------------
class AsyncLLMRunner:
    def __init__(self, model: str, temperature: float = 0.2, max_tokens: int = 1000, concurrency: int = 12):
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if not base_url or not api_key:
            raise RuntimeError("Missing BASE_URL or API_KEY in .env")
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.sem = asyncio.Semaphore(concurrency)

    async def chat(self, sys_prompt: str, user_prompt: str) -> Tuple[str, int, int]:
        model_l = self.model.lower()
        use_think = any(k in model_l for k in ("qwen3", "qwen-flash", "qwen-plus", "qwen-max"))
        extra_body = {"enable_thinking": False} if use_think else None

        last_err = None
        for attempt in range(4):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        extra_body=extra_body,
                    )
                text = resp.choices[0].message.content or ""
                pt = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(resp.usage, "completion_tokens", 0) or 0)
                return text, pt, ct
            except Exception as e:
                last_err = e
                await asyncio.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")


def _worker_system_prompt(benchmark: str, role_name: str) -> str:
    desc = MMLU_ROLES.get(role_name, "").strip()
    if benchmark == "hotpotqa":
        return (
            f"{desc}\n"
            "Use the reference passages and any peer agents' analyses critically. "
            "Give a concise reasoning trace and end with: Final Answer: <concise exact answer>"
        )
    return (
        f"{desc}\n"
        "Reason step by step and end your final line with: The answer is X (where X is a single letter A-J)."
    )


def _decision_system_prompt(benchmark: str) -> str:
    if benchmark == "hotpotqa":
        return (
            "You are the final decision maker for a multi-hop reading comprehension question. "
            "Review the reference passages and the frontier agents' answers carefully, then output ONLY "
            "the concise final answer on the final line as: Final Answer: <concise exact answer>"
        )
    return (
        "You are the final decision maker for a multiple-choice question. "
        "Review the question, options, and the frontier agents' analyses carefully, then end your final line with: "
        "The answer is X (where X is a single letter A-J)."
    )


async def execute_canonical_graph(
    runner: AsyncLLMRunner,
    benchmark: str,
    task_text: str,
    rec: Dict[str, Any],
    c_key: CanonicalGraphKey,
    id_to_role: Dict[int, str],
) -> Dict[str, Any]:
    """Execute canonical DAG (c_roles, c_bits) in topological order with N=1 Solo Bypass
    and frontier-leaf-only decision wiring."""
    c_roles, c_bits = c_key
    n = len(c_roles)
    c_edges = _canonical_edges_from_bits(n, c_bits)
    preds: List[List[int]] = [[] for _ in range(n)]
    for u, v in c_edges:
        preds[v].append(u)

    # Topological wave execution (nodes in same depth wave can run concurrently!)
    _, _, depths, _ = dag_topological_coords(n, c_edges)
    max_depth = max(depths) if depths else 0

    outputs: Dict[int, str] = {}
    prompt_toks = 0
    comp_toks = 0
    api_calls = 0

    for d_level in range(max_depth + 1):
        wave_nodes = [u for u, dep in enumerate(depths) if dep == d_level]
        coros = []
        for u in wave_nodes:
            r_name = id_to_role[c_roles[u]]
            sys_p = _worker_system_prompt(benchmark, r_name)
            user_p = f"The task is:\n\n{task_text}\n"
            if preds[u]:
                peer_str = "\n\n".join(
                    f"Agent {p}, role is {id_to_role[c_roles[p]]}, output is:\n\n{outputs[p]}"
                    for p in sorted(preds[u])
                )
                user_p += f"\nAt the same time, the outputs of upstream agents are as follows:\n\n{peer_str}\n"
            coros.append(runner.chat(sys_p, user_p))
        results = await asyncio.gather(*coros)
        for u, (txt, pt, ct) in zip(wave_nodes, results):
            outputs[u] = txt
            prompt_toks += pt
            comp_toks += ct
            api_calls += 1

    if n == 1:
        final_text = outputs[0]
        leaves = [0]
    else:
        leaves = select_frontier_leaves(n, c_edges)
        sys_d = _decision_system_prompt(benchmark)
        leaf_str = "\n\n".join(
            f"Frontier Agent {u} ({id_to_role[c_roles[u]]}):\n{outputs[u]}" for u in leaves
        )
        user_d = f"The task is:\n\n{task_text}\n\nFrontier agents' outputs:\n\n{leaf_str}\n"
        final_text, pt, ct = await runner.chat(sys_d, user_d)
        prompt_toks += pt
        comp_toks += ct
        api_calls += 1

    graded = grade_answer(benchmark, rec, final_text)
    return {
        "canonical_key": [list(c_roles), int(c_bits)],
        "num_nodes": n,
        "frontier_leaves": leaves,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": prompt_toks + comp_toks,
        "api_calls": api_calls,
        "final_text": final_text,
        **graded,
    }


def ck_to_str(c_key: CanonicalGraphKey) -> str:
    return json.dumps([list(c_key[0]), int(c_key[1])])


def str_to_ck(s: str) -> CanonicalGraphKey:
    arr = json.loads(s)
    return (tuple(int(x) for x in arr[0]), int(arr[1]))


def build_tree_for_task(
    task_id: str,
    task_emb: torch.Tensor,
    role_embs: torch.Tensor,
    branch_schedule: Sequence[int],
    exec_map: Dict[str, Dict[str, Any]],
    c_ref: float,
) -> PrefixTree:
    """Reconstruct exact PrefixTree from deterministic schedule and cached canonical executions."""
    R = role_embs.shape[0]
    sims = F.cosine_similarity(task_emb.unsqueeze(0), role_embs, dim=-1).tolist()
    ranked_roles = sorted(range(R), key=lambda r: (-sims[r], r))

    tree = PrefixTree(task_id=task_id, max_nodes=len(branch_schedule))
    k0 = min(branch_schedule[0], R)
    frontier: List[TrajectoryKey] = []
    for r in ranked_roles[:k0]:
        ck = Trajectory(((r, 0),)).canonical_graph_key()
        res = exec_map[ck_to_str(ck)]
        child = tree.add_prefix((), (r, 0), score=res["score"], cost=res["total_tokens"] / c_ref)
        frontier.append(child)

    for t in range(1, len(branch_schedule)):
        k_t = branch_schedule[t]
        next_frontier: List[TrajectoryKey] = []
        for parent_key in frontier:
            used_roles = {r for r, _ in parent_key}
            unused = [r for r in ranked_roles if r not in used_roles]
            pool = unused if len(unused) >= k_t else (unused + [r for r in ranked_roles if r in used_roles])

            edges = trajectory_to_edges(parent_key)
            _, _, _, front_flags = dag_topological_coords(t, edges)
            front_mask = mask_list_to_int(front_flags)

            cand_actions: List[Tuple[int, int]] = [(pool[0], front_mask)]
            if k_t >= 2 and len(pool) >= 2:
                alt_mask = 0 if t == 1 else (1 << (t - 1))
                if (pool[1], alt_mask) not in cand_actions:
                    cand_actions.append((pool[1], alt_mask))

            for act in cand_actions:
                child_traj = Trajectory(parent_key + (act,))
                ck = child_traj.canonical_graph_key()
                res = exec_map[ck_to_str(ck)]
                child_key = tree.add_prefix(parent_key, act, score=res["score"], cost=res["total_tokens"] / c_ref)
                next_frontier.append(child_key)
        frontier = next_frontier
    return tree


def task_cluster_bootstrap_ci(
    per_task_diffs: Dict[str, List[float]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-by-task bootstrap 95% CI for mean difference."""
    task_ids = sorted(per_task_diffs.keys())
    if not task_ids:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_tasks": 0}
    rng = np.random.default_rng(seed)
    all_vals = [v for tid in task_ids for v in per_task_diffs[tid]]
    obs_mean = float(np.mean(all_vals))
    boot_means = np.empty(n_boot, dtype=np.float64)
    n_t = len(task_ids)
    for b in range(n_boot):
        sampled = rng.integers(0, n_t, size=n_t)
        vals = [v for idx in sampled for v in per_task_diffs[task_ids[idx]]]
        boot_means[b] = float(np.mean(vals))
    return {
        "mean": obs_mean,
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "n_tasks": n_t,
    }


async def run_domain_stage_a(
    benchmark: str,
    out_dir: Path,
    llm_name: str,
    branch_schedule: Tuple[int, ...],
    concurrency: int,
    lam_reexec: float,
) -> Dict[str, Any]:
    dom_dir = out_dir / benchmark
    dom_dir.mkdir(parents=True, exist_ok=True)
    cache_jsonl = dom_dir / "prefix_trees_trainval.jsonl"

    role_names = sorted(MMLU_ROLES.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    mandatory = build_mandatory_router_menu(role_to_id)

    encoder = FrozenMiniLMTokenEncoder()
    role_embs = encoder.encode_role_descriptions([f"{r}: {MMLU_ROLES[r].strip()}" for r in role_names])

    data_path = (
        GDESIGNER_ROOT / "datasets/new_benchmarks/hotpotqa_200.jsonl"
        if benchmark == "hotpotqa"
        else GDESIGNER_ROOT / "datasets/mmlu_pro/mmlu_pro_200.jsonl"
    )
    raw_records = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()][:40]
    items = [{"task_id": r.get("id", r.get("question_id", f"{benchmark}_{i}")), "rec": r} for i, r in enumerate(raw_records)]
    tr_items, va_items = group_split_by_task_id(items, val_ratio=0.2, seed=42)
    val_ids = {x["task_id"] for x in va_items}

    # Load already-completed tasks for crash-safe resume
    completed: Dict[str, Dict[str, Any]] = {}
    if cache_jsonl.exists():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                completed[obj["task_id"]] = obj
    print(f"[{benchmark}] Loaded {len(completed)}/{len(items)} cached tasks.", flush=True)

    runner = AsyncLLMRunner(model=llm_name, temperature=0.2, max_tokens=1000, concurrency=concurrency)
    task_embs: Dict[str, torch.Tensor] = {}

    t_start = time.time()
    for idx, it in enumerate(items):
        tid = it["task_id"]
        rec = it["rec"]
        embed_text = rec["question"] if benchmark == "hotpotqa" else f"{rec['question']} " + " ".join(rec.get("options", []))
        h_tok, m_x = encoder.encode_task_tokens(embed_text)
        t_emb = (h_tok * m_x.unsqueeze(-1)).sum(dim=0) / m_x.sum().clamp(min=1.0)
        task_embs[tid] = t_emb

        if tid in completed:
            continue

        task_text = format_task(benchmark, rec)
        plan = plan_task_prefix_tree(t_emb, role_embs, branch_schedule=branch_schedule, mandatory_trajs=mandatory)

        # Collect unique canonical keys to execute for this task
        # Re-extract unique keys deterministically
        R = role_embs.shape[0]
        sims = F.cosine_similarity(t_emb.unsqueeze(0), role_embs, dim=-1).tolist()
        ranked_roles = sorted(range(R), key=lambda r: (-sims[r], r))
        k0 = min(branch_schedule[0], R)
        frontier: List[TrajectoryKey] = [((r, 0),) for r in ranked_roles[:k0]]
        all_tks: List[TrajectoryKey] = list(frontier)
        for t in range(1, len(branch_schedule)):
            k_t = branch_schedule[t]
            nxt: List[TrajectoryKey] = []
            for pk in frontier:
                used = {r for r, _ in pk}
                unused = [r for r in ranked_roles if r not in used]
                pool = unused if len(unused) >= k_t else (unused + [r for r in ranked_roles if r in used])
                _, _, _, fflags = dag_topological_coords(t, trajectory_to_edges(pk))
                fmask = mask_list_to_int(fflags)
                cands = [(pool[0], fmask)]
                if k_t >= 2 and len(pool) >= 2:
                    am = 0 if t == 1 else (1 << (t - 1))
                    if (pool[1], am) not in cands:
                        cands.append((pool[1], am))
                for act in cands:
                    ck_t = pk + (act,)
                    nxt.append(ck_t)
                    all_tks.append(ck_t)
            frontier = nxt

        unique_cks: List[CanonicalGraphKey] = []
        seen_ck = set()
        for tk in all_tks:
            ck = Trajectory(tk).canonical_graph_key()
            if ck not in seen_ck:
                seen_ck.add(ck)
                unique_cks.append(ck)
        for mtr in mandatory.values():
            ck = mtr.canonical_graph_key()
            if ck not in seen_ck:
                seen_ck.add(ck)
                unique_cks.append(ck)

        t0 = time.time()
        coros = [execute_canonical_graph(runner, benchmark, task_text, rec, ck, id_to_role) for ck in unique_cks]
        exec_results = await asyncio.gather(*coros)
        exec_map = {ck_to_str(ck): res for ck, res in zip(unique_cks, exec_results)}

        entry = {
            "task_id": tid,
            "split": "val" if tid in val_ids else "train",
            "branch_schedule": list(branch_schedule),
            "num_unique_graphs": len(unique_cks),
            "total_api_calls": sum(r["api_calls"] for r in exec_results),
            "total_tokens": sum(r["total_tokens"] for r in exec_results),
            "exec_map": exec_map,
        }
        with cache_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        completed[tid] = entry
        print(
            f"[{benchmark}] Task {idx+1}/{len(items)} ({entry['split']}) done in {time.time()-t0:.1f}s | "
            f"graphs={len(unique_cks)} calls={entry['total_api_calls']} tok={entry['total_tokens']:,}",
            flush=True,
        )

    # Compute C_ref strictly from RefMulti-4 on the 32 train tasks ONLY
    ref_multi_ck_str = ck_to_str(mandatory["RefMulti-4"].canonical_graph_key())
    train_ref_tokens = [
        completed[it["task_id"]]["exec_map"][ref_multi_ck_str]["total_tokens"] for it in tr_items
    ]
    c_ref = float(np.mean(train_ref_tokens))
    print(f"[{benchmark}] C_ref (RefMulti-4 mean tokens on 32 train tasks) = {c_ref:.1f}", flush=True)

    # Independent Batch 2 Re-Execution Retention Check on 8 val tasks
    # Filter strictly: non-empty EXPANDED prefixes where Bellman prefers expansion strictly > STOP
    reexec_pairs: List[Dict[str, Any]] = []
    for it in va_items:
        tid = it["task_id"]
        rec = it["rec"]
        tree = build_tree_for_task(
            tid, task_embs[tid], role_embs, branch_schedule, completed[tid]["exec_map"], c_ref
        )
        b_res = bellman_backup(tree, lam=lam_reexec)
        for pkey in tree.trainable_prefixes():
            if len(pkey) == 0:
                continue  # non-empty prefixes only
            q_map = b_res.q_star[pkey]
            v_stop = q_map[STOP_ACTION]
            best_act, best_q = max(q_map.items(), key=lambda kv: kv[1])
            if best_act != STOP_ACTION and best_q > v_stop + 1e-9:
                term_key = b_res.best_terminal_traj[pkey][best_act]
                reexec_pairs.append({
                    "task_id": tid,
                    "rec": rec,
                    "prefix_key": [list(x) for x in pkey],
                    "terminal_key": [list(x) for x in term_key],
                    "prefix_ck": Trajectory(pkey).canonical_graph_key(),
                    "terminal_ck": Trajectory(term_key).canonical_graph_key(),
                    "batch1_v_stop": v_stop,
                    "batch1_q_star": best_q,
                    "batch1_adv": best_q - v_stop,
                })

    print(
        f"[{benchmark}] Re-Execution Check (lam={lam_reexec}): {len(reexec_pairs)} qualifying beneficial prefixes across 8 val tasks.",
        flush=True,
    )

    # Execute locked (G(tau_<t), G(tau*(a*))) independently under batch_id=2 (NO cache reuse!)
    reexec_records = []
    per_task_b1: Dict[str, List[float]] = {}
    per_task_b2: Dict[str, List[float]] = {}

    async def _run_pair(pair: Dict[str, Any]) -> Dict[str, Any]:
        task_text = format_task(benchmark, pair["rec"])
        res_stop, res_term = await asyncio.gather(
            execute_canonical_graph(runner, benchmark, task_text, pair["rec"], pair["prefix_ck"], id_to_role),
            execute_canonical_graph(runner, benchmark, task_text, pair["rec"], pair["terminal_ck"], id_to_role),
        )
        u_stop_2 = res_stop["score"] - lam_reexec * (res_stop["total_tokens"] / c_ref)
        u_term_2 = res_term["score"] - lam_reexec * (res_term["total_tokens"] / c_ref)
        return {
            "task_id": pair["task_id"],
            "prefix_key": pair["prefix_key"],
            "terminal_key": pair["terminal_key"],
            "batch1_adv": pair["batch1_adv"],
            "batch2_u_stop": u_stop_2,
            "batch2_u_term": u_term_2,
            "batch2_adv": u_term_2 - u_stop_2,
            "batch2_score_stop": res_stop["score"],
            "batch2_score_term": res_term["score"],
            "batch2_tok_stop": res_stop["total_tokens"],
            "batch2_tok_term": res_term["total_tokens"],
        }

    if reexec_pairs:
        reexec_records = await asyncio.gather(*[_run_pair(p) for p in reexec_pairs])
        for rr in reexec_records:
            per_task_b1.setdefault(rr["task_id"], []).append(rr["batch1_adv"])
            per_task_b2.setdefault(rr["task_id"], []).append(rr["batch2_adv"])

    ci_b1 = task_cluster_bootstrap_ci(per_task_b1)
    ci_b2 = task_cluster_bootstrap_ci(per_task_b2)
    retention = (ci_b2["mean"] / ci_b1["mean"]) if ci_b1["ci_low"] > 0 else None

    summary = {
        "benchmark": benchmark,
        "branch_schedule": list(branch_schedule),
        "c_ref_train32": c_ref,
        "lam_reexec": lam_reexec,
        "n_reexec_prefixes": len(reexec_records),
        "batch1_adv_ci": ci_b1,
        "batch2_adv_ci": ci_b2,
        "retention_ratio": retention,
        "stage_a_pass": bool(len(reexec_records) > 0 and ci_b2["mean"] > 0.0),
        "elapsed_sec": round(time.time() - t_start, 2),
        "records": reexec_records,
    }
    (dom_dir / "reexec_retention_check.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[{benchmark}] STAGE A DONE | n_reexec={len(reexec_records)} | "
        f"B1_adv={ci_b1['mean']:.4f} | B2_adv={ci_b2['mean']:.4f} [{ci_b2['ci_low']:.4f}, {ci_b2['ci_high']:.4f}] | "
        f"retention={retention} | PASS={summary['stage_a_pass']}",
        flush=True,
    )
    return summary


async def main():
    parser = argparse.ArgumentParser(description="EXP-02 Stage A Collector + Re-Execution Check")
    parser.add_argument("--benchmarks", nargs="+", default=["hotpotqa", "mmlu_pro"])
    parser.add_argument("--out_dir", type=Path, default=REPO_ROOT / "results/pilot_prefix_mu_arg")
    parser.add_argument("--llm_name", default="qwen-flash")
    parser.add_argument("--schedule", type=int, nargs="+", default=[2, 2, 2, 1, 1])
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--lam_reexec", type=float, default=0.05)
    args = parser.parse_args()

    all_summaries = {}
    for b in args.benchmarks:
        all_summaries[b] = await run_domain_stage_a(
            benchmark=b,
            out_dir=args.out_dir,
            llm_name=args.llm_name,
            branch_schedule=tuple(args.schedule),
            concurrency=args.concurrency,
            lam_reexec=args.lam_reexec,
        )
    (args.out_dir / "stage_a_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    asyncio.run(main())
