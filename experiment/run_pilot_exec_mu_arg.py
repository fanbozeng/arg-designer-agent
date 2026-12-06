"""EXP-03 Pilot: EXEC-MU-ARG (Execution-Aware Marginal-Utility Autoregressive Graph Expansion).

Evaluates EXEC-MU-ARG against 5 strong baselines + 3 zero-API ablations on HotpotQA & MMLU-Pro
(exact same 32 Train / 8 Val / 160 Held-Out Test split and C_ref as EXP-01 & EXP-02):
  1. Solo-Matched         : Knowlegable Expert (N=1)
  2. SC@3                 : Same-role Knowlegable Expert x3 parallel majority vote
  3. SC@5                 : Same-role Knowlegable Expert x5 parallel majority vote
  4. HetParallel-5        : 5 orthogonal heterogeneous experts + multi-parent verifier on disagreement
  5. PreExec Prefix-MU-ARG: EXP-02 pre-execution baseline (loaded from EXP-02 summary)
  6. EXEC-MU-ARG          : Full online execution-aware Bellman Q-policy (+ ablations & Pareto lambda sweep)

All LLM calls use qwen-flash, temperature=0.2, logprobs=True, top_logprobs=5, with crash-safe JSONL caching.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_pilot_stage_a import (
    GDESIGNER_ROOT,
    MMLU_ROLES,
    _normalize_answer,
    format_task,
    grade_answer,
)
from experiment.run_pilot_stage_b import paired_bootstrap_ci
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.exec_mu_arg import (
    COGNITIVE_HELPER_ROLES,
    OnlineStepRecord,
    build_online_state_features,
    confidence_weighted_vote,
    extract_logprob_stats,
    select_orthogonal_role_order,
    simulate_policy_on_task,
    train_exec_mu_policy,
)
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder


# ---------------------------------------------------------------------------
# Async LLM Runner with Logprobs Extraction
# ---------------------------------------------------------------------------
class AsyncLogprobLLMRunner:
    def __init__(self, model: str = "qwen-flash", temperature: float = 0.2, max_tokens: int = 1000, concurrency: int = 12):
        load_dotenv(REPO_ROOT / ".env")
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if not api_key:
            raise RuntimeError("Missing API_KEY in .env")
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.sem = asyncio.Semaphore(concurrency)

    async def call(self, system_prompt: str, user_prompt: str, max_retries: int = 5) -> Dict[str, Any]:
        for attempt in range(max_retries):
            try:
                async with self.sem:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        logprobs=True,
                        top_logprobs=5,
                    )
                choice = resp.choices[0]
                text = choice.message.content or ""
                usage = resp.usage
                ptok = int(usage.prompt_tokens) if usage else 0
                ctok = int(usage.completion_tokens) if usage else 0

                lp_payload: List[Dict[str, Any]] = []
                if choice.logprobs and choice.logprobs.content:
                    for item in choice.logprobs.content:
                        tops = []
                        if item.top_logprobs:
                            for tp in item.top_logprobs:
                                tops.append({"token": tp.token, "logprob": float(tp.logprob)})
                        lp_payload.append({"token": item.token, "logprob": float(item.logprob), "top_logprobs": tops})

                lp_stats = extract_logprob_stats(lp_payload, completion_tokens=ctok)
                return {
                    "text": text,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "total_tokens": ptok + ctok,
                    "lp_stats": lp_stats,
                }
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
        raise RuntimeError("Unreachable")


def parse_and_grade(benchmark: str, text: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    g = grade_answer(benchmark, rec, text)
    pred = str(g["pred"])
    norm_pred = pred.strip().upper() if benchmark == "mmlu_pro" else _normalize_answer(pred)
    return {
        "score": float(g["score"]),
        "em": float(g["em"]),
        "f1": float(g["f1"]),
        "pred": pred,
        "norm_pred": norm_pred,
        "gold": str(g["gold"]),
    }


def grade_raw_pred(benchmark: str, raw_pred: str, rec: Dict[str, Any]) -> Tuple[float, float, float]:
    """Grade an already-extracted raw prediction string using exact benchmark grading."""
    if benchmark == "mmlu_pro":
        wrapped = f"The answer is {raw_pred}"
    else:
        wrapped = f"Final Answer: {raw_pred}"
    g = grade_answer(benchmark, rec, wrapped)
    return float(g["score"]), float(g["em"]), float(g["f1"])


async def execute_task_pool(
    runner: AsyncLogprobLLMRunner,
    benchmark: str,
    task_id: str,
    rec: Dict[str, Any],
    role_order: List[int],
    id_to_role: Dict[int, str],
    role_descs: Dict[str, str],
    include_sc_extra: bool,
    reuse_pool: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute 5 orthogonal parallel experts (+ 4 SC extra on test) + targeted verifiers on disagreement."""
    task_text = format_task(benchmark, rec)
    anchor_role = id_to_role[role_order[0]]

    reuse_anchor = reuse_pool["het_nodes"][0] if reuse_pool is not None else None
    reuse_sc = reuse_pool["sc_extra"] if (reuse_pool is not None and include_sc_extra) else None

    het_coros = []
    het_rids_to_call = role_order[1:] if reuse_anchor is not None else role_order
    for r_id in het_rids_to_call:
        r_name = id_to_role[r_id]
        sys_p = f"You are a {r_name}. {role_descs[r_name].strip()}"
        het_coros.append(runner.call(sys_p, task_text))

    sc_coros = []
    if include_sc_extra and reuse_sc is None:
        sys_anchor = f"You are a {anchor_role}. {role_descs[anchor_role].strip()}"
        for _ in range(4):
            sc_coros.append(runner.call(sys_anchor, task_text))

    all_res = await asyncio.gather(*(het_coros + sc_coros)) if (het_coros or sc_coros) else []
    het_raw = all_res[: len(het_coros)]
    sc_raw = all_res[len(het_coros) :]

    het_nodes = []
    if reuse_anchor is not None:
        anchor_copy = dict(reuse_anchor)
        anchor_copy["role_id"] = role_order[0]
        anchor_copy["role_name"] = anchor_role
        het_nodes.append(anchor_copy)
    for r_id, res in zip(het_rids_to_call, het_raw):
        g = parse_and_grade(benchmark, res["text"], rec)
        het_nodes.append({
            "role_id": r_id,
            "role_name": id_to_role[r_id],
            "text": res["text"],
            "total_tokens": res["total_tokens"],
            "lp_stats": res["lp_stats"],
            **g,
        })

    if reuse_sc is not None:
        sc_extra = list(reuse_sc)
    else:
        sc_extra = []
        for res in sc_raw:
            g = parse_and_grade(benchmark, res["text"], rec)
            sc_extra.append({
                "text": res["text"],
                "total_tokens": res["total_tokens"],
                "lp_stats": res["lp_stats"],
                **g,
            })

    # 2. Targeted Multi-Parent Verification ONLY at steps t in {2,3,4,5} where het_nodes[:t] disagree
    ver_sys = (
        "You are an objective Critic and Verifier. Multiple independent experts produced conflicting answers "
        "to the same question. Carefully inspect each expert's reasoning, identify errors or hallucinations, "
        "and provide the single most accurate final answer following the exact output format requested."
    )
    ver_tasks: Dict[int, Any] = {}
    for t in range(2, len(het_nodes) + 1):
        norms = [n["norm_pred"] for n in het_nodes[:t]]
        if len(set(norms)) > 1:
            parts = [f"Question:\n{task_text}\n\nIndependent Expert Answers:"]
            for k, nd in enumerate(het_nodes[:t]):
                parts.append(f"--- Expert {k+1} ({nd['role_name']}) ---\n{nd['text']}")
            parts.append(
                "\nSynthesize and verify the reasoning above. Identify which expert is correct (or derive the right answer) "
                "and end your final line with the exact required answer format."
            )
            ver_tasks[t] = runner.call(ver_sys, "\n\n".join(parts))

    ver_results: Dict[str, Dict[str, Any]] = {}
    if ver_tasks:
        ts = list(ver_tasks.keys())
        vres_list = await asyncio.gather(*(ver_tasks[t] for t in ts))
        for t, vr in zip(ts, vres_list):
            g = parse_and_grade(benchmark, vr["text"], rec)
            ver_results[str(t)] = {
                "total_tokens": vr["total_tokens"],
                "lp_stats": vr["lp_stats"],
                **g,
            }

    total_api = len(het_coros) + len(sc_coros) + len(ver_results)
    return {
        "task_id": task_id,
        "role_order": role_order,
        "het_nodes": het_nodes,
        "sc_extra": sc_extra,
        "verifiers": ver_results,
        "total_api_calls": total_api,
    }


def build_step_records_for_task(
    benchmark: str,
    rec: Dict[str, Any],
    pool: Dict[str, Any],
    resp_embs_unit: List[torch.Tensor],
    task_emb_unit: torch.Tensor,
    c_ref: float,
    lam: float,
    use_logprobs: bool = True,
    use_orthocov: bool = True,
) -> List[OnlineStepRecord]:
    """Construct exact OnlineStepRecord[1..5] for one task & lambda from its cached pool."""
    het = pool["het_nodes"]
    verifiers = pool["verifiers"]
    records: List[OnlineStepRecord] = []

    cum_tok = 0
    for t in range(1, len(het) + 1):
        cum_tok += int(het[t - 1]["total_tokens"])
        stats_so_far = [het[k]["lp_stats"] for k in range(t)]
        norms = [het[k]["norm_pred"] for k in range(t)]
        raws = [het[k]["pred"] for k in range(t)]

        feats, vote = build_online_state_features(
            step_t=t,
            node_stats=stats_so_far,
            norm_answers=norms,
            raw_answers=raws,
            resp_embs_unit=resp_embs_unit[:t],
            task_emb_unit=task_emb_unit,
            cum_tokens=cum_tok,
            c_ref=c_ref,
            lam=lam,
            max_nodes=len(het),
            use_logprobs=use_logprobs,
            use_orthocov=use_orthocov,
        )

        # STOP uses Solo at t=1, unanimous answer when unanimous, or confidence-weighted vote (0 extra tokens!)
        if t == 1:
            stop_score = float(het[0]["score"])
        elif vote["is_unanimous"] > 0.5:
            stop_score = float(het[0]["score"])
        else:
            stop_score, _, _ = grade_raw_pred(benchmark, vote["pred_raw"], rec)

        ver = verifiers.get(str(t))
        ver_score = float(ver["score"]) if ver is not None else None
        ver_tokens = (cum_tok + int(ver["total_tokens"])) if ver is not None else None

        records.append(
            OnlineStepRecord(
                step_t=t,
                features=feats,
                is_unanimous=(vote["is_unanimous"] > 0.5),
                stop_score=stop_score,
                stop_tokens=cum_tok,
                verify_score=ver_score,
                verify_tokens=ver_tokens,
            )
        )
    return records


def majority_vote_pred(norms: Sequence[str], raws: Sequence[str]) -> str:
    cnt = Counter(n if n else "__EMPTY__" for n in norms)
    top_k = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    for n, r in zip(norms, raws):
        if (n if n else "__EMPTY__") == top_k:
            return r
    return raws[0]


async def run_domain_exp03(
    benchmark: str,
    out_dir: Path,
    llm_name: str,
    lam_eval: float,
    concurrency: int,
    seed: int,
    role_pool: str = "persona",
    reuse_solo_from: Optional[str] = None,
) -> Dict[str, Any]:
    dom_dir = out_dir / benchmark
    dom_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen C_ref from EXP-02
    exp02_reexec = json.loads(
        (REPO_ROOT / f"results/pilot_prefix_mu_arg/{benchmark}/reexec_retention_check.json").read_text(encoding="utf-8")
    )
    c_ref = float(exp02_reexec["c_ref_train32"])

    if role_pool == "cognitive":
        role_descs = {"Knowlegable Expert": MMLU_ROLES["Knowlegable Expert"], **COGNITIVE_HELPER_ROLES}
        role_names = ["Knowlegable Expert"] + list(COGNITIVE_HELPER_ROLES.keys())
    else:
        role_descs = dict(MMLU_ROLES)
        role_names = sorted(role_descs.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    anchor_id = role_to_id["Knowlegable Expert"]

    encoder = FrozenMiniLMTokenEncoder()
    raw_role_embs = encoder.encode_role_descriptions([f"{r}: {role_descs[r].strip()}" for r in role_names]).cpu()

    data_path = (
        GDESIGNER_ROOT / "datasets/new_benchmarks/hotpotqa_200.jsonl"
        if benchmark == "hotpotqa"
        else GDESIGNER_ROOT / "datasets/mmlu_pro/mmlu_pro_200.jsonl"
    )
    all_records = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tv_raw = all_records[:40]
    test_raw = all_records[40:200]
    assert len(test_raw) == 160

    tv_items = [{"task_id": r.get("id", r.get("question_id", f"{benchmark}_{i}")), "rec": r} for i, r in enumerate(tv_raw)]
    tr_items, va_items = group_split_by_task_id(tv_items, val_ratio=0.2, seed=42)
    test_items = [{"task_id": r.get("id", r.get("question_id", f"{benchmark}_test_{i}")), "rec": r} for i, r in enumerate(test_raw)]

    # Precompute task embeddings & orthogonal role orders
    all_split_items = [(x, "train") for x in tr_items] + [(x, "val") for x in va_items] + [(x, "test") for x in test_items]
    task_embs_unit: Dict[str, torch.Tensor] = {}
    role_orders: Dict[str, List[int]] = {}
    for x, _ in all_split_items:
        tid = x["task_id"]
        rec = x["rec"]
        embed_text = rec["question"] if benchmark == "hotpotqa" else f"{rec['question']} " + " ".join(rec.get("options", []))
        h_tok, m_x = encoder.encode_task_tokens(embed_text)
        h_tok, m_x = h_tok.cpu(), m_x.cpu()
        mean_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
        task_embs_unit[tid] = F.normalize(mean_emb.unsqueeze(0), p=2, dim=-1).squeeze(0)
        role_orders[tid] = select_orthogonal_role_order(mean_emb, raw_role_embs, anchor_role_id=anchor_id, max_nodes=5)

    # Optional reuse of Solo anchor + SC rollouts from an existing run
    reuse_pools: Dict[str, Dict[str, Any]] = {}
    if reuse_solo_from:
        rp_path = Path(reuse_solo_from) / benchmark / "exec_pools.jsonl"
        if rp_path.exists():
            for line in rp_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    reuse_pools[obj["task_id"]] = obj
            print(f"[{benchmark}] Loaded {len(reuse_pools)} reuse pools (Solo+SC) from {rp_path}", flush=True)

    # Crash-safe JSONL cache for train/val/test execution pools
    cache_path = dom_dir / "exec_pools.jsonl"
    pools: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                pools[obj["task_id"]] = obj

    pending = [(x, sp) for x, sp in all_split_items if x["task_id"] not in pools]
    print(f"\n[{benchmark}] ({role_pool}) Cached pools: {len(pools)}/200 | Pending: {len(pending)}", flush=True)

    runner = AsyncLogprobLLMRunner(model=llm_name, temperature=0.2, max_tokens=1000, concurrency=concurrency)
    t0 = time.time()
    total_new_calls = 0
    for idx, (x, sp) in enumerate(pending, start=1):
        tid = x["task_id"]
        pool = await execute_task_pool(
            runner=runner,
            benchmark=benchmark,
            task_id=tid,
            rec=x["rec"],
            role_order=role_orders[tid],
            id_to_role=id_to_role,
            role_descs=role_descs,
            include_sc_extra=(sp == "test"),
            reuse_pool=reuse_pools.get(tid),
        )
        pool["split"] = sp
        pools[tid] = pool
        total_new_calls += pool["total_api_calls"]
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(pool, ensure_ascii=False) + "\n")
        if idx % 10 == 0 or idx == len(pending):
            print(
                f"[{benchmark}] Pool {idx}/{len(pending)} ({sp}) done in {time.time()-t0:.1f}s | cum_new_calls={total_new_calls}",
                flush=True,
            )

    # Encode all 5 heterogeneous rationales per task with frozen MiniLM (fast, <10s total)
    print(f"[{benchmark}] Encoding live rationales for Exec-OrthoCov...", flush=True)
    resp_embs_by_tid: Dict[str, List[torch.Tensor]] = {}
    for x, _ in all_split_items:
        tid = x["task_id"]
        texts = [nd["text"][:1000] for nd in pools[tid]["het_nodes"]]
        embs = encoder.encode_role_descriptions(texts).cpu()
        embs_u = F.normalize(embs, p=2, dim=-1)
        resp_embs_by_tid[tid] = [embs_u[k] for k in range(embs_u.shape[0])]

    # Train EXEC-MU-ARG & 3 zero-API ablations on train32 + val8
    lam_grid = (0.0, 0.05, 0.15)
    variants = [
        ("EXEC-MU-ARG", True, True, True),
        ("EXEC-MU-ARG (w/o logprobs)", False, True, True),
        ("EXEC-MU-ARG (w/o VERIFY)", True, False, True),
        ("EXEC-MU-ARG (w/o OrthoCov)", True, True, False),
    ]

    trained_variants: Dict[str, Any] = {}
    for v_name, use_lp, allow_ver, use_oc in variants:
        tr_by_lam = {
            lam: [
                build_step_records_for_task(
                    benchmark, x["rec"], pools[x["task_id"]], resp_embs_by_tid[x["task_id"]], task_embs_unit[x["task_id"]],
                    c_ref=c_ref, lam=lam, use_logprobs=use_lp, use_orthocov=use_oc
                )
                for x in tr_items
            ]
            for lam in lam_grid
        }
        va_eval = [
            build_step_records_for_task(
                benchmark, x["rec"], pools[x["task_id"]], resp_embs_by_tid[x["task_id"]], task_embs_unit[x["task_id"]],
                c_ref=c_ref, lam=lam_eval, use_logprobs=use_lp, use_orthocov=use_oc
            )
            for x in va_items
        ]
        mdl, f_mean, f_std, log = train_exec_mu_policy(
            tr_by_lam, va_eval, c_ref=c_ref, lam_eval=lam_eval, allow_verify=allow_ver, seed=seed
        )
        trained_variants[v_name] = (mdl, f_mean, f_std, use_lp, allow_ver, use_oc, log)
        print(f"[{benchmark}] {v_name:28s} trained | val_U={log['best_val_u']} (ep {log['best_epoch']})", flush=True)

    # Evaluate all baselines + EXEC-MU-ARG variants on Held-Out Test 160
    method_rows: Dict[str, List[Dict[str, Any]]] = {
        "Solo-Matched": [],
        "SC@3": [],
        "SC@5": [],
        "HetParallel-5": [],
    }
    for v_name, *_ in variants:
        method_rows[v_name] = []

    for x in test_items:
        tid = x["task_id"]
        rec = x["rec"]
        pool = pools[tid]
        het = pool["het_nodes"]
        sc_all = [het[0]] + pool["sc_extra"]

        # 1. Solo-Matched
        s0 = het[0]
        method_rows["Solo-Matched"].append({
            "task_id": tid, "score": s0["score"], "em": s0["em"], "f1": s0["f1"],
            "tokens": s0["total_tokens"], "utility": s0["score"] - lam_eval * s0["total_tokens"] / c_ref,
            "num_nodes": 1, "used_verify": False,
        })

        # 2. SC@3 & 3. SC@5
        for k, m_name in [(3, "SC@3"), (5, "SC@5")]:
            sub = sc_all[:k]
            pred_raw = majority_vote_pred([n["norm_pred"] for n in sub], [n["pred"] for n in sub])
            sc, em, f1 = grade_raw_pred(benchmark, pred_raw, rec)
            tok = sum(int(n["total_tokens"]) for n in sub)
            method_rows[m_name].append({
                "task_id": tid, "score": sc, "em": em, "f1": f1,
                "tokens": tok, "utility": sc - lam_eval * tok / c_ref,
                "num_nodes": k, "used_verify": False,
            })

        # 4. HetParallel-5 (5 orthogonal experts + verifier if disagreeing)
        tok5 = sum(int(n["total_tokens"]) for n in het)
        ver5 = pool["verifiers"].get("5")
        if ver5 is not None:
            sc5, em5, f1_5 = float(ver5["score"]), float(ver5["em"]), float(ver5["f1"])
            tok5 += int(ver5["total_tokens"])
            used_v5 = True
            n5 = 6
        else:
            sc5, em5, f1_5 = float(het[0]["score"]), float(het[0]["em"]), float(het[0]["f1"])
            used_v5 = False
            n5 = 5
        method_rows["HetParallel-5"].append({
            "task_id": tid, "score": sc5, "em": em5, "f1": f1_5,
            "tokens": tok5, "utility": sc5 - lam_eval * tok5 / c_ref,
            "num_nodes": n5, "used_verify": used_v5,
        })

        # 5. EXEC-MU-ARG & ablations
        for v_name, (mdl, f_mean, f_std, use_lp, allow_ver, use_oc, _) in trained_variants.items():
            steps = build_step_records_for_task(
                benchmark, rec, pool, resp_embs_by_tid[tid], task_embs_unit[tid],
                c_ref=c_ref, lam=lam_eval, use_logprobs=use_lp, use_orthocov=use_oc
            )
            sim = simulate_policy_on_task(mdl, steps, f_mean, f_std, lam=lam_eval, c_ref=c_ref, allow_verify=allow_ver)
            # Re-extract exact em/f1 for reporting
            t_stop = sim["stop_step"]
            if sim["used_verify"]:
                vr = pool["verifiers"][str(t_stop)]
                em_v, f1_v = float(vr["em"]), float(vr["f1"])
            elif t_stop == 1 or steps[t_stop - 1].is_unanimous:
                em_v, f1_v = float(het[0]["em"]), float(het[0]["f1"])
            else:
                ans_lps = [het[k]["lp_stats"]["ans_lp"] if use_lp else 0.0 for k in range(t_stop)]
                vote = confidence_weighted_vote(
                    [het[k]["norm_pred"] for k in range(t_stop)],
                    [het[k]["pred"] for k in range(t_stop)],
                    ans_lps,
                )
                _, em_v, f1_v = grade_raw_pred(benchmark, vote["pred_raw"], rec)

            method_rows[v_name].append({
                "task_id": tid, "score": sim["score"], "em": em_v, "f1": f1_v,
                "tokens": sim["tokens"], "utility": sim["utility"],
                "num_nodes": sim["num_nodes"], "used_verify": sim["used_verify"],
                "stop_step": t_stop,
            })

    # Pareto curve for EXEC-MU-ARG across lam in {0.0, 0.05, 0.15}
    mdl_full, fm_full, fs_full, _, _, _, _ = trained_variants["EXEC-MU-ARG"]
    pareto = {}
    for lam_p in (0.0, 0.05, 0.15):
        p_scores, p_toks, p_us, p_nodes = [], [], [], []
        for x in test_items:
            tid = x["task_id"]
            steps = build_step_records_for_task(
                benchmark, x["rec"], pools[tid], resp_embs_by_tid[tid], task_embs_unit[tid],
                c_ref=c_ref, lam=lam_p, use_logprobs=True, use_orthocov=True
            )
            sim = simulate_policy_on_task(mdl_full, steps, fm_full, fs_full, lam=lam_p, c_ref=c_ref, allow_verify=True)
            p_scores.append(sim["score"])
            p_toks.append(sim["tokens"])
            p_us.append(sim["utility"])
            p_nodes.append(sim["num_nodes"])
        pareto[str(lam_p)] = {
            "score": float(np.mean(p_scores)),
            "avg_tokens": float(np.mean(p_toks)),
            "avg_nodes": float(np.mean(p_nodes)),
            "utility": float(np.mean(p_us)),
        }

    # Summarize all methods
    solo_ems = [r["em"] for r in method_rows["Solo-Matched"]]
    summaries: Dict[str, Any] = {}
    per_task_u: Dict[str, List[float]] = {}
    for m, rows in method_rows.items():
        prr = [1.0 if (s < 0.5 and r["em"] >= 0.5) else 0.0 for s, r in zip(solo_ems, rows)]
        ntr = [1.0 if (s >= 0.5 and r["em"] < 0.5) else 0.0 for s, r in zip(solo_ems, rows)]
        per_task_u[m] = [r["utility"] for r in rows]
        summaries[m] = {
            "score": float(np.mean([r["score"] for r in rows])),
            "em": float(np.mean([r["em"] for r in rows])),
            "f1": float(np.mean([r["f1"] for r in rows])),
            "avg_tokens": float(np.mean([r["tokens"] for r in rows])),
            "utility": float(np.mean([r["utility"] for r in rows])),
            "prr_all": float(np.mean(prr)),
            "ntr_all": float(np.mean(ntr)),
            "solo_rate": float(np.mean([1.0 if r["num_nodes"] == 1 else 0.0 for r in rows])),
            "avg_nodes": float(np.mean([r["num_nodes"] for r in rows])),
            "verify_rate": float(np.mean([1.0 if r["used_verify"] else 0.0 for r in rows])),
        }

    # Load PreExec Prefix-MU-ARG from EXP-02 for direct reference
    exp02_sum = json.loads((REPO_ROOT / "results/pilot_prefix_mu_arg/stage_b_summary.json").read_text(encoding="utf-8"))
    exp02_m = exp02_sum["domains"][benchmark]["methods"]["Prefix-MU-ARG"]
    summaries["PreExec Prefix-MU-ARG (EXP-02)"] = {
        "score": exp02_m["score"], "em": exp02_m["em"], "f1": exp02_m["f1"],
        "avg_tokens": exp02_m["avg_tokens"], "utility": exp02_m["utility"],
        "prr_all": exp02_m["prr_all"], "ntr_all": exp02_m["ntr_all"],
        "solo_rate": exp02_m["solo_rate"], "avg_nodes": exp02_m["avg_nodes"], "verify_rate": 0.0,
    }

    comps = {}
    for base in ["Solo-Matched", "SC@3", "SC@5", "HetParallel-5"]:
        comps[f"EXEC-MU-ARG_vs_{base}_U"] = paired_bootstrap_ci(per_task_u["EXEC-MU-ARG"], per_task_u[base], seed=seed)

    dom_out = {
        "benchmark": benchmark,
        "c_ref_train32": c_ref,
        "lam_eval": lam_eval,
        "methods": summaries,
        "pareto": pareto,
        "comparisons": comps,
        "per_task_u": per_task_u,
    }
    (dom_dir / "exp03_summary.json").write_text(json.dumps(dom_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return dom_out


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    all_dom: Dict[str, Any] = {}
    for bench in args.benchmarks:
        all_dom[bench] = await run_domain_exp03(
            benchmark=bench,
            out_dir=out_dir,
            llm_name=args.llm,
            lam_eval=args.lam,
            concurrency=args.concurrency,
            seed=args.seed,
            role_pool=args.role_pool,
            reuse_solo_from=args.reuse_solo_from,
        )

    gate: Dict[str, Any] = {}
    if "hotpotqa" in all_dom and "mmlu_pro" in all_dom:
        methods = list(all_dom["hotpotqa"]["methods"].keys())
        macro_u = {
            m: 0.5 * (all_dom["hotpotqa"]["methods"][m]["utility"] + all_dom["mmlu_pro"]["methods"][m]["utility"])
            for m in methods
        }

        rng = np.random.default_rng(args.seed)
        n_boot = 2000
        def macro_ci(m_a: str, m_b: str) -> Dict[str, float]:
            d_hp = np.asarray(all_dom["hotpotqa"]["per_task_u"][m_a]) - np.asarray(all_dom["hotpotqa"]["per_task_u"][m_b])
            d_mm = np.asarray(all_dom["mmlu_pro"]["per_task_u"][m_a]) - np.asarray(all_dom["mmlu_pro"]["per_task_u"][m_b])
            i_hp = rng.integers(0, len(d_hp), size=(n_boot, len(d_hp)))
            i_mm = rng.integers(0, len(d_mm), size=(n_boot, len(d_mm)))
            boots = 0.5 * (d_hp[i_hp].mean(axis=1) + d_mm[i_mm].mean(axis=1))
            return {
                "mean_diff": float(0.5 * (d_hp.mean() + d_mm.mean())),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
            }

        ci_solo = macro_ci("EXEC-MU-ARG", "Solo-Matched")
        ci_sc3 = macro_ci("EXEC-MU-ARG", "SC@3")
        ci_sc5 = macro_ci("EXEC-MU-ARG", "SC@5")
        ci_het5 = macro_ci("EXEC-MU-ARG", "HetParallel-5")

        baselines_to_beat = ["Solo-Matched", "SC@3", "SC@5", "HetParallel-5", "PreExec Prefix-MU-ARG (EXP-02)"]
        beats_all = all(macro_u["EXEC-MU-ARG"] > macro_u[b] for b in baselines_to_beat)
        ci_pass = (ci_solo["ci_low"] > 0.0) or (ci_sc5["ci_low"] > 0.0)
        hp_safe = (all_dom["hotpotqa"]["methods"]["EXEC-MU-ARG"]["score"] - all_dom["hotpotqa"]["methods"]["Solo-Matched"]["score"]) >= -0.005
        mm_gain = all_dom["mmlu_pro"]["methods"]["EXEC-MU-ARG"]["score"] > all_dom["mmlu_pro"]["methods"]["Solo-Matched"]["score"]

        gate = {
            "macro_u": macro_u,
            "macro_diff_vs_Solo": ci_solo,
            "macro_diff_vs_SC3": ci_sc3,
            "macro_diff_vs_SC5": ci_sc5,
            "macro_diff_vs_HetParallel5": ci_het5,
            "beats_all_baselines_point": beats_all,
            "ci_lower_gt_0_vs_solo_or_sc5": ci_pass,
            "hotpotqa_safe_ge_minus_0.5pct": hp_safe,
            "mmlu_pro_strictly_beats_solo": mm_gain,
            "exp03_gate_pass": bool(beats_all and ci_pass and hp_safe and mm_gain),
        }
        print("\n=== EXP-03 MACRO-AVERAGE GATE VERDICT ===", flush=True)
        print(json.dumps(gate, indent=2, ensure_ascii=False), flush=True)

    final_out = {
        "gate": gate,
        "domains": {k: {kk: vv for kk, vv in v.items() if kk != "per_task_u"} for k, v in all_dom.items()},
    }
    (out_dir / "exp03_pilot_summary.json").write_text(json.dumps(final_out, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-03 Pilot: EXEC-MU-ARG")
    parser.add_argument("--benchmarks", nargs="+", default=["hotpotqa", "mmlu_pro"])
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "results/pilot_exec_mu_arg"))
    parser.add_argument("--llm", type=str, default="qwen-flash")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--role_pool", choices=["persona", "cognitive"], default="persona")
    parser.add_argument("--reuse_solo_from", type=str, default=None, help="Reuse Solo anchor + SC rollouts from prior out_dir")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
