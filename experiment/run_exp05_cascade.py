"""EXP-05: Progressive Cascade EXEC-MU-ARG (1 -> 2 -> 3+Verifier) with max_tokens=None.

Fixes the 3 root-cause bottlenecks found in EXP-04:
  1. max_tokens=None (matches official ARG-Designer llm.py, eliminating truncation blanks).
  2. Progressive 1 -> 2 (early-agree) -> 3+Verifier escalation (cuts escalation cost by >50%).
  3. Zero-leakage public-doctest/syntax check for code domains (prevents verifier regressions).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_exec_mu_arg_5domain import (
    format_5domain_task,
    get_embed_text,
    grade_5domain,
    make_task_id,
    select_sc_pred_and_grade,
)
from experiment.run_pilot_stage_a import MMLU_ROLES
from experiment.run_pilot_stage_b import paired_bootstrap_ci
from experiment.run_unified_5benchmarks import extract_code, load_benchmark, prepend_prompt_imports
from mas_framework.tools.coding.python_executor import PyExecutor
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.exec_mu_arg import (
    COGNITIVE_HELPER_ROLES,
    extract_logprob_stats,
    extract_lp_vector,
    fit_calibrated_risk_base,
    select_orthogonal_role_order,
)
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder


class UnlimitedLogprobLLMRunner:
    """Async OpenAI runner with max_tokens=None (no truncation) and logprobs=True."""

    def __init__(self, model: str = "qwen-flash", temperature: float = 0.2, concurrency: int = 16):
        load_dotenv(REPO_ROOT / ".env")
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if not api_key:
            raise RuntimeError("Missing API_KEY in .env")
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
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
                        max_tokens=None,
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
                        tops = [{"token": tp.token, "logprob": float(tp.logprob)} for tp in (item.top_logprobs or [])]
                        lp_payload.append({"token": item.token, "logprob": float(item.logprob), "top_logprobs": tops})
                return {
                    "text": text,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "total_tokens": ptok + ctok,
                    "lp_stats": extract_logprob_stats(lp_payload, completion_tokens=ctok),
                }
            except Exception:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
        raise RuntimeError("Unreachable")


def extract_public_doctests(prompt: str, entry_point: str) -> List[str]:
    """Extract ONLY public >>> examples from the task prompt (zero hidden test leakage)."""
    asserts: List[str] = []
    for m in re.finditer(r">>>\s*(" + re.escape(entry_point) + r"\([^\n]+?\))\s*\n\s*([^\n]+)", prompt):
        call_expr = m.group(1).strip()
        expected = m.group(2).strip()
        if expected and not expected.startswith(">>>"):
            asserts.append(f"assert {call_expr} == {expected}")
    return asserts


def check_public_code_self_test(rec: Dict[str, Any], code: str) -> Tuple[bool, bool]:
    """Return (syntax_ok, public_examples_ok) using ONLY prompt doctests."""
    if not code.strip():
        return False, False
    full_code = prepend_prompt_imports(rec["prompt"], code)
    try:
        compile(full_code, "<candidate>", "exec")
    except SyntaxError:
        return False, False
    pub_tests = extract_public_doctests(rec["prompt"], rec["entry_point"])
    if not pub_tests:
        return True, True
    try:
        ok, _, _ = PyExecutor().execute(full_code, pub_tests, timeout=5)
        return True, bool(ok)
    except Exception:
        return True, False


async def collect_cascade_pool(
    runner: UnlimitedLogprobLLMRunner,
    benchmark: str,
    task_id: str,
    rec: Dict[str, Any],
    role_order: List[int],
    id_to_role: Dict[int, str],
    role_descs: Dict[str, str],
) -> Dict[str, Any]:
    """Collect 3 cognitive experts (1, 2, 3) + conditional verifier@3 on disagreement."""
    task_text = format_5domain_task(benchmark, rec)
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")

    coros = []
    for r_id in role_order[:3]:
        r_name = id_to_role[r_id]
        coros.append(runner.call(f"You are a {r_name}. {role_descs[r_name].strip()}", task_text))
    raw_res = await asyncio.gather(*coros)

    nodes = []
    for r_id, res in zip(role_order[:3], raw_res):
        g = grade_5domain(benchmark, rec, res["text"])
        syn_ok, pub_ok = check_public_code_self_test(rec, g["pred"]) if is_code else (True, True)
        nodes.append({
            "role_id": r_id,
            "role_name": id_to_role[r_id],
            "text": res["text"],
            "total_tokens": res["total_tokens"],
            "lp_stats": res["lp_stats"],
            "syntax_ok": syn_ok,
            "public_ok": pub_ok,
            **g,
        })

    # Verifier@3 only if all 3 disagree
    ver3 = None
    norms3 = [n["norm_pred"] for n in nodes]
    if len(set(norms3)) > 1:
        if is_code:
            ver_sys = (
                "You are a senior Code Reviewer. Three independent experts wrote Python solutions. "
                "Pick or fix the best solution and output ONLY one ```python ... ``` block."
            )
            tail = "\nOutput ONLY the verified Python implementation inside one ```python ... ``` block."
        else:
            ver_sys = (
                "You are an objective Critic and Verifier. Three experts produced conflicting answers. "
                "Identify errors and end your final line with the exact required answer format."
            )
            tail = "\nIdentify the correct answer and end your final line with the exact required format."
        parts = [f"Task:\n{task_text}\n\nExpert Solutions:"]
        for k, nd in enumerate(nodes):
            parts.append(f"--- Expert {k+1} ({nd['role_name']}) ---\n{nd['text']}")
        parts.append(tail)
        vr = await runner.call(ver_sys, "\n\n".join(parts))
        vg = grade_5domain(benchmark, rec, vr["text"])
        syn_ok, pub_ok = check_public_code_self_test(rec, vg["pred"]) if is_code else (True, True)
        ver3 = {"total_tokens": vr["total_tokens"], "lp_stats": vr["lp_stats"], "syntax_ok": syn_ok, "public_ok": pub_ok, **vg}

    return {
        "task_id": task_id,
        "nodes": nodes,
        "ver3": ver3,
        "api_calls": 3 + (1 if ver3 is not None else 0),
    }


def eval_cascade_outcome(benchmark: str, rec: Dict[str, Any], pool: Dict[str, Any], esc: bool) -> Tuple[float, int, float]:
    """Simulate progressive 1 -> 2 (early agree) -> 3+Verifier cascade."""
    nodes = pool["nodes"]
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    s0 = nodes[0]
    if not esc:
        return float(s0["score"]), int(s0["total_tokens"]), 1.0

    # Step 2: call helper 1
    s1 = nodes[1]
    tok2 = int(s0["total_tokens"]) + int(s1["total_tokens"])
    if is_code:
        # If both pass public doctests or agree, stop at 2 without calling 3rd/verifier
        if s0["public_ok"] and s1["public_ok"] and s0["norm_pred"] == s1["norm_pred"]:
            return float(s0["score"]), tok2, 2.0
    else:
        if s0["norm_pred"] == s1["norm_pred"]:
            return float(s0["score"]), tok2, 2.0

    # Step 3: call helper 2 (+ verifier if still disagreeing)
    s2 = nodes[2]
    tok3 = tok2 + int(s2["total_tokens"])
    if is_code:
        # Prefer candidates passing syntax + public doctests; break ties by confidence
        cands = [s0, s1, s2]
        passing = [c for c in cands if c["syntax_ok"] and c["public_ok"]]
        if passing:
            best_c = max(passing, key=lambda c: c["lp_stats"]["mean_lp"])
            return float(best_c["score"]), tok3, 3.0
        # Fallback to verifier@3 if none passed public doctests
        vr3 = pool["ver3"]
        if vr3 is not None:
            return float(vr3["score"]), tok3 + int(vr3["total_tokens"]), 4.0
        return float(s0["score"]), tok3, 3.0

    norms3 = [n["norm_pred"] for n in nodes]
    if len(set(norms3)) == 1:
        return float(s0["score"]), tok3, 3.0
    vr3 = pool["ver3"]
    if vr3 is not None:
        return float(vr3["score"]), tok3 + int(vr3["total_tokens"]), 4.0
    sc3, _, _ = select_sc_pred_and_grade(benchmark, rec, nodes)
    return sc3, tok3, 3.0


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    role_descs = {"Knowlegable Expert": MMLU_ROLES["Knowlegable Expert"], **COGNITIVE_HELPER_ROLES}
    role_names = ["Knowlegable Expert"] + list(COGNITIVE_HELPER_ROLES.keys())
    id_to_role = {i: r for i, r in enumerate(role_names)}
    encoder = FrozenMiniLMTokenEncoder()
    raw_role_embs = encoder.encode_role_descriptions([f"{r}: {role_descs[r].strip()}" for r in role_names]).cpu()
    runner = UnlimitedLogprobLLMRunner(model=args.llm, temperature=0.2, concurrency=args.concurrency)

    all_solo_u, all_casc_u, all_rand_u, all_full_u = [], [], [], []
    for bench in args.benchmarks:
        ds, _ = load_benchmark(bench)
        tv_items = [{"task_id": make_task_id(bench, r, i), "rec": r} for i, r in enumerate(ds[:40])]
        te_items = [{"task_id": make_task_id(bench, r, 40 + i), "rec": r} for i, r in enumerate(ds[40:])]

        dom_dir = out_dir / bench
        dom_dir.mkdir(parents=True, exist_ok=True)
        cache_path = dom_dir / "cascade_pools.jsonl"
        pools: Dict[str, Dict[str, Any]] = {}
        if cache_path.exists():
            for l in cache_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    o = json.loads(l)
                    pools[o["task_id"]] = o

        all_items = tv_items + te_items
        pending = [x for x in all_items if x["task_id"] not in pools]
        print(f"\n[{bench}] Total={len(all_items)} | Cached={len(pools)} | Pending={len(pending)}", flush=True)
        t0 = time.time()
        for idx, x in enumerate(pending, start=1):
            tid = x["task_id"]
            h_tok, m_x = encoder.encode_task_tokens(get_embed_text(bench, x["rec"]))
            h_tok, m_x = h_tok.cpu(), m_x.cpu()
            mean_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
            r_order = select_orthogonal_role_order(mean_emb, raw_role_embs, anchor_role_id=0, max_nodes=5)
            pool = await collect_cascade_pool(runner, bench, tid, x["rec"], r_order, id_to_role, role_descs)
            pools[tid] = pool
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(pool, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(pending):
                print(f"[{bench}] {idx}/{len(pending)} done in {time.time()-t0:.1f}s", flush=True)

        # Calibrate c_ref on train/val 40
        c_ref = float(np.mean([eval_cascade_outcome(bench, x["rec"], pools[x["task_id"]], True)[1] for x in tv_items]))
        tv_recs = []
        for x in tv_items:
            p = pools[x["task_id"]]
            s0 = p["nodes"][0]
            psc, ptk, _ = eval_cascade_outcome(bench, x["rec"], p, True)
            tv_recs.append({
                "solo_lp_stats": s0["lp_stats"], "solo_score": float(s0["score"]), "solo_em": float(s0["em"]),
                "solo_tokens": int(s0["total_tokens"]), "panel_score": psc, "panel_tokens": ptk,
            })
        rb = fit_calibrated_risk_base(tv_recs, c_ref=c_ref, reg_c=0.5, seed=42)

        solo_u, casc_u, full_u = [], [], []
        solo_sc, casc_sc, full_sc, casc_n, casc_tok = [], [], [], [], []
        esc_flags = []
        for x in te_items:
            p = pools[x["task_id"]]
            s0 = p["nodes"][0]
            su = float(s0["score"]) - args.lam * int(s0["total_tokens"]) / c_ref
            fsc, ftk, _ = eval_cascade_outcome(bench, x["rec"], p, True)
            fu = fsc - args.lam * ftk / c_ref
            is_code = bench in ("humaneval_plus", "mbpp_plus")
            force_code_esc = is_code and (not s0["public_ok"])
            esc = force_code_esc or (rb.base_margin(extract_lp_vector(s0["lp_stats"]), args.lam) >= 0.0)
            esc_flags.append(esc)
            solo_u.append(su); solo_sc.append(float(s0["score"]))
            full_u.append(fu); full_sc.append(fsc)
            if esc:
                csc, ctk, cnn = eval_cascade_outcome(bench, x["rec"], p, True)
                casc_u.append(csc - args.lam * ctk / c_ref); casc_sc.append(csc); casc_tok.append(ctk); casc_n.append(cnn)
            else:
                casc_u.append(su); casc_sc.append(float(s0["score"])); casc_tok.append(int(s0["total_tokens"])); casc_n.append(1.0)

        p_rand = float(np.mean(esc_flags))
        rand_u = [(1.0 - p_rand) * s + p_rand * f for s, f in zip(solo_u, full_u)]
        all_solo_u.append(np.array(solo_u)); all_casc_u.append(np.array(casc_u))
        all_rand_u.append(np.array(rand_u)); all_full_u.append(np.array(full_u))

        ci_s = paired_bootstrap_ci(casc_u, solo_u, seed=42)
        ci_r = paired_bootstrap_ci(casc_u, rand_u, seed=42)
        print(f"\n=== [{bench}] N={len(te_items)} | esc={sum(esc_flags)}/{len(te_items)} ({p_rand:.1%}) | C_ref={c_ref:.0f} ===")
        print(f"  Solo-Matched : Score={np.mean(solo_sc):.4f} | U={np.mean(solo_u):.4f}")
        print(f"  FullCascade-3: Score={np.mean(full_sc):.4f} | U={np.mean(full_u):.4f}")
        print(f"  Rand@K       : U={np.mean(rand_u):.4f}")
        print(f"  EXP05-Cascade: Score={np.mean(casc_sc):.4f} | avgN={np.mean(casc_n):.2f} | tok={np.mean(casc_tok):.0f} | U={np.mean(casc_u):.4f}")
        print(f"  vs Solo CI   : {ci_s['mean_diff']:+.4f} [{ci_s['ci_low']:+.4f}, {ci_s['ci_high']:+.4f}]")
        print(f"  vs Rand@K CI : {ci_r['mean_diff']:+.4f} [{ci_r['ci_low']:+.4f}, {ci_r['ci_high']:+.4f}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=["mmlu_pro", "humaneval_plus"])
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "results/exp05_cascade"))
    parser.add_argument("--llm", type=str, default="qwen-flash")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
