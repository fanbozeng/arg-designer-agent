"""EXP-04 Full 5-Domain Runner: EXEC-MU-ARG v2 (Cognitive-Strategy Diversity + F-DAGNN + Exec-OrthoCov + LambdaAdaLN).

Runs the 3 remaining benchmarks (AQUA, HumanEval+, MBPP+) with crash-safe JSONL caching,
combines with the already-completed cognitive pools for HotpotQA & MMLU-Pro, and evaluates:
  - Solo-Matched (Knowlegable Expert, N=1, T=0.2)
  - SC@3 & SC@5 (Same-role parallel voting, zero test-case leakage)
  - CogParallel-5 (5 cognitive experts parallel + conditional multi-parent Verifier)
  - EXEC-Base (CalibratedRiskBase closed-form Bayes-optimal escalation)
  - EXEC-FDAGNN (Unified V2: F-DAGNN + Exec-OrthoCov + LambdaAdaLN zero-init residual)
  - ARG-Designer (EXP-01 official 5-domain baseline loaded from results/5domain_baseline/)

Produces the complete 5-domain 996-task Held-Out summary & paired task-cluster bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_pilot_exec_mu_arg import AsyncLogprobLLMRunner, majority_vote_pred
from experiment.run_pilot_stage_a import GDESIGNER_ROOT, MMLU_ROLES, _normalize_answer, grade_answer
from experiment.run_pilot_stage_b import paired_bootstrap_ci
from experiment.run_unified_5benchmarks import (
    LETTERS,
    extract_choice_letter,
    extract_code,
    load_benchmark,
    prepend_prompt_imports,
)
from mas_framework.tools.coding.python_executor import PyExecutor
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.exec_mu_arg import (
    COGNITIVE_HELPER_ROLES,
    extract_lp_vector,
    select_orthogonal_role_order,
    train_exec_fdagnn_controller,
)
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder


def format_5domain_task(benchmark: str, rec: Dict[str, Any]) -> str:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        return (
            f"{rec['prompt'].rstrip()}\n\n"
            "Write a clean, self-contained Python implementation inside a single ```python ... ``` code block."
        )
    if benchmark in ("mmlu_pro", "aqua"):
        opts = "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(rec["options"]))
        return (
            f"Category: {rec.get('category', 'math' if benchmark == 'aqua' else 'general')}\n"
            f"Question: {rec['question']}\n\nOptions:\n{opts}\n\n"
            "Reason step by step and end your final line with: The answer is X (where X is a single letter A-J)."
        )
    return (
        f"Reference Passages:\n{rec['context']}\n\nQuestion: {rec['question']}\n\n"
        "Reason step by step using the passages above, then end your final line with: Final Answer: <concise answer>"
    )


def get_embed_text(benchmark: str, rec: Dict[str, Any]) -> str:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        return str(rec["prompt"])[:1200]
    if benchmark == "hotpotqa":
        return str(rec["question"])
    return f"{rec['question']} " + " ".join(rec.get("options", []))


def normalize_code_for_vote(code: str) -> str:
    lines = [re.sub(r"#.*$", "", l).strip() for l in code.splitlines()]
    return "\n".join(l for l in lines if l)


def grade_5domain(benchmark: str, rec: Dict[str, Any], text: str) -> Dict[str, Any]:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        code = extract_code(text)
        eval_code = prepend_prompt_imports(rec["prompt"], code)
        try:
            ok, _, _ = PyExecutor().execute(eval_code, [rec["test"]], timeout=10)
        except Exception:
            ok = False
        sc = 1.0 if ok else 0.0
        return {
            "score": sc,
            "em": sc,
            "f1": sc,
            "pred": code,
            "norm_pred": normalize_code_for_vote(code),
            "gold": rec["entry_point"],
        }
    if benchmark == "aqua":
        pred = extract_choice_letter(text)
        gold = str(rec["answer"]).strip().upper()
        sc = 1.0 if pred == gold else 0.0
        return {"score": sc, "em": sc, "f1": sc, "pred": pred, "norm_pred": pred, "gold": gold}
    g = grade_answer(benchmark, rec, text)
    pred = str(g["pred"])
    norm_pred = pred.strip().upper() if benchmark == "mmlu_pro" else _normalize_answer(pred)
    return {"score": float(g["score"]), "em": float(g["em"]), "f1": float(g["f1"]), "pred": pred, "norm_pred": norm_pred, "gold": str(g["gold"])}


def select_sc_pred_and_grade(benchmark: str, rec: Dict[str, Any], nodes: Sequence[Dict[str, Any]]) -> Tuple[float, float, float]:
    """Zero-leakage SC@K aggregation: majority vote (with confidence tie-break for code/ties)."""
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        # Group by normalized code; break ties by highest mean_lp (zero hidden test leakage!)
        cnt = Counter(n["norm_pred"] for n in nodes)
        best_norm = max(
            cnt.keys(),
            key=lambda k: (cnt[k], max(n["lp_stats"]["mean_lp"] for n in nodes if n["norm_pred"] == k)),
        )
        for n in nodes:
            if n["norm_pred"] == best_norm:
                return float(n["score"]), float(n["em"]), float(n["f1"])
        return float(nodes[0]["score"]), float(nodes[0]["em"]), float(nodes[0]["f1"])

    pred_raw = majority_vote_pred([n["norm_pred"] for n in nodes], [n["pred"] for n in nodes])
    wrapped = f"The answer is {pred_raw}" if benchmark in ("mmlu_pro", "aqua") else f"Final Answer: {pred_raw}"
    g = grade_5domain(benchmark, rec, wrapped)
    return g["score"], g["em"], g["f1"]


async def execute_5domain_task_pool(
    runner: AsyncLogprobLLMRunner,
    benchmark: str,
    task_id: str,
    rec: Dict[str, Any],
    role_order: List[int],
    id_to_role: Dict[int, str],
    role_descs: Dict[str, str],
    include_sc_extra: bool,
) -> Dict[str, Any]:
    task_text = format_5domain_task(benchmark, rec)
    anchor_role = id_to_role[role_order[0]]
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")

    het_coros = []
    for r_id in role_order:
        r_name = id_to_role[r_id]
        sys_p = f"You are a {r_name}. {role_descs[r_name].strip()}"
        het_coros.append(runner.call(sys_p, task_text))

    sc_coros = []
    if include_sc_extra:
        sys_anchor = f"You are a {anchor_role}. {role_descs[anchor_role].strip()}"
        for _ in range(4):
            sc_coros.append(runner.call(sys_anchor, task_text))

    all_res = await asyncio.gather(*(het_coros + sc_coros))
    het_raw = all_res[: len(role_order)]
    sc_raw = all_res[len(role_order) :]

    het_nodes = []
    for r_id, res in zip(role_order, het_raw):
        g = grade_5domain(benchmark, rec, res["text"])
        het_nodes.append({
            "role_id": r_id,
            "role_name": id_to_role[r_id],
            "text": res["text"],
            "total_tokens": res["total_tokens"],
            "lp_stats": res["lp_stats"],
            **g,
        })

    sc_extra = []
    for res in sc_raw:
        g = grade_5domain(benchmark, rec, res["text"])
        sc_extra.append({
            "text": res["text"],
            "total_tokens": res["total_tokens"],
            "lp_stats": res["lp_stats"],
            **g,
        })

    # Conditional Multi-Parent Verifier ONLY at t=5 if the 5 cognitive experts disagree
    ver_results: Dict[str, Dict[str, Any]] = {}
    norms5 = [n["norm_pred"] for n in het_nodes]
    if len(set(norms5)) > 1:
        if is_code:
            ver_sys = (
                "You are a senior Code Reviewer and Verifier. Five independent experts wrote candidate Python "
                "implementations for the same specification. Carefully inspect each solution for logic bugs, "
                "edge-case failures, and efficiency, then output the single corrected, verified Python implementation "
                "inside one ```python ... ``` code block."
            )
            tail_inst = "\nOutput ONLY the single best, verified Python implementation inside one ```python ... ``` code block."
        else:
            ver_sys = (
                "You are an objective Critic and Verifier. Multiple independent experts produced conflicting answers "
                "to the same question. Carefully inspect each expert's reasoning, identify errors or hallucinations, "
                "and provide the single most accurate final answer following the exact output format requested."
            )
            tail_inst = (
                "\nSynthesize and verify the reasoning above. Identify which expert is correct (or derive the right answer) "
                "and end your final line with the exact required answer format."
            )
        parts = [f"Task:\n{task_text}\n\nIndependent Expert Solutions:"]
        for k, nd in enumerate(het_nodes):
            parts.append(f"--- Expert {k+1} ({nd['role_name']}) ---\n{nd['text']}")
        parts.append(tail_inst)
        vr = await runner.call(ver_sys, "\n\n".join(parts))
        vg = grade_5domain(benchmark, rec, vr["text"])
        ver_results["5"] = {"total_tokens": vr["total_tokens"], "lp_stats": vr["lp_stats"], **vg}

    return {
        "task_id": task_id,
        "role_order": role_order,
        "het_nodes": het_nodes,
        "sc_extra": sc_extra,
        "verifiers": ver_results,
        "total_api_calls": len(het_coros) + len(sc_coros) + len(ver_results),
    }


def make_task_id(benchmark: str, rec: Dict[str, Any], idx: int) -> str:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        return str(rec["task_id"])
    return str(rec.get("id", rec.get("question_id", f"{benchmark}_{idx}" if idx < 40 else f"{benchmark}_test_{idx-40}")))


async def ensure_domain_pools(
    benchmark: str,
    out_dir: Path,
    llm_name: str,
    concurrency: int,
    encoder: FrozenMiniLMTokenEncoder,
    role_descs: Dict[str, str],
    role_names: List[str],
    raw_role_embs: torch.Tensor,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load or collect crash-safe execution pools for all tasks (40 train/val + held-out test)."""
    ds, _ = load_benchmark(benchmark)
    tv_raw = ds[:40]
    test_raw = ds[40:]

    tv_items = [{"task_id": make_task_id(benchmark, r, i), "rec": r} for i, r in enumerate(tv_raw)]
    tr_items, va_items = group_split_by_task_id(tv_items, val_ratio=0.2, seed=42)
    test_items = [{"task_id": make_task_id(benchmark, r, 40 + i), "rec": r} for i, r in enumerate(test_raw)]

    # Reuse already-completed cognitive pools for hotpotqa & mmlu_pro!
    prior_cog = REPO_ROOT / f"results/pilot_exec_mu_arg_cog/{benchmark}/exec_pools.jsonl"
    dom_dir = out_dir / benchmark
    dom_dir.mkdir(parents=True, exist_ok=True)
    cache_path = dom_dir / "exec_pools.jsonl"

    pools: Dict[str, Dict[str, Any]] = {}
    for p in (prior_cog, cache_path):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    pools[obj["task_id"]] = obj

    all_split = [(x, "train") for x in tr_items] + [(x, "val") for x in va_items] + [(x, "test") for x in test_items]
    pending = [(x, sp) for x, sp in all_split if x["task_id"] not in pools]
    print(f"\n[{benchmark}] Total={len(all_split)} (Train={len(tr_items)}, Val={len(va_items)}, Test={len(test_items)}) | Cached={len(pools)} | Pending={len(pending)}", flush=True)

    if pending:
        id_to_role = {i: r for i, r in enumerate(role_names)}
        anchor_id = role_names.index("Knowlegable Expert")
        runner = AsyncLogprobLLMRunner(model=llm_name, temperature=0.2, max_tokens=1000, concurrency=concurrency)
        t0 = time.time()
        cum_calls = 0
        for idx, (x, sp) in enumerate(pending, start=1):
            tid = x["task_id"]
            h_tok, m_x = encoder.encode_task_tokens(get_embed_text(benchmark, x["rec"]))
            h_tok, m_x = h_tok.cpu(), m_x.cpu()
            mean_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
            r_order = select_orthogonal_role_order(mean_emb, raw_role_embs, anchor_role_id=anchor_id, max_nodes=5)

            pool = await execute_5domain_task_pool(
                runner=runner,
                benchmark=benchmark,
                task_id=tid,
                rec=x["rec"],
                role_order=r_order,
                id_to_role=id_to_role,
                role_descs=role_descs,
                include_sc_extra=(sp == "test"),
            )
            pool["split"] = sp
            pools[tid] = pool
            cum_calls += pool["total_api_calls"]
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(pool, ensure_ascii=False) + "\n")
            if idx % 10 == 0 or idx == len(pending):
                print(f"[{benchmark}] Pool {idx}/{len(pending)} ({sp}) done in {time.time()-t0:.1f}s | cum_calls={cum_calls}", flush=True)

    return tr_items, va_items, test_items, pools


def evaluate_domain_v2(
    benchmark: str,
    tr_items: List[Dict[str, Any]],
    va_items: List[Dict[str, Any]],
    test_items: List[Dict[str, Any]],
    pools: Dict[str, Dict[str, Any]],
    encoder: FrozenMiniLMTokenEncoder,
    solo_role_emb: torch.Tensor,
    lam: float,
    seed: int,
) -> Dict[str, Any]:
    """Train CalibratedRiskBase + ExecFDAGNNController on train/val and evaluate all methods on Held-Out Test."""
    # Compute C_ref: use frozen EXP-02 value for hotpotqa/mmlu_pro; mean train32 CogParallel-5 tokens for other 3 domains
    exp02_reexec = REPO_ROOT / f"results/pilot_prefix_mu_arg/{benchmark}/reexec_retention_check.json"
    if exp02_reexec.exists():
        c_ref = float(json.loads(exp02_reexec.read_text(encoding="utf-8"))["c_ref_train32"])
    else:
        tr_toks = []
        for x in tr_items:
            p = pools[x["task_id"]]
            tk = sum(int(n["total_tokens"]) for n in p["het_nodes"])
            if "5" in p["verifiers"]:
                tk += int(p["verifiers"]["5"]["total_tokens"])
            tr_toks.append(tk)
        c_ref = float(np.mean(tr_toks))

    def build_rec_list(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for x in items:
            tid = x["task_id"]
            p = pools[tid]
            h_tok, m_x = encoder.encode_task_tokens(get_embed_text(benchmark, x["rec"]))
            h_tok, m_x = h_tok.cpu(), m_x.cpu()
            t_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
            resp_emb = encoder.encode_role_descriptions([p["het_nodes"][0]["text"][:1000]])[0].cpu()

            het = p["het_nodes"]
            s0 = het[0]
            tok5 = sum(int(n["total_tokens"]) for n in het)
            vr5 = p["verifiers"].get("5")
            if vr5 is not None:
                p_sc, p_em, p_tk, p_nn = float(vr5["score"]), float(vr5["em"]), tok5 + int(vr5["total_tokens"]), 6
            else:
                p_sc, p_em, p_tk, p_nn = float(s0["score"]), float(s0["em"]), tok5, 5

            out.append({
                "task_id": tid,
                "rec": x["rec"],
                "pool": p,
                "task_emb": t_emb,
                "solo_role_emb": solo_role_emb,
                "solo_resp_emb": resp_emb,
                "solo_lp_stats": s0["lp_stats"],
                "solo_score": float(s0["score"]),
                "solo_em": float(s0["em"]),
                "solo_tokens": int(s0["total_tokens"]),
                "panel_score": p_sc,
                "panel_em": p_em,
                "panel_tokens": p_tk,
                "panel_nodes": p_nn,
            })
        return out

    tr_recs = build_rec_list(tr_items)
    va_recs = build_rec_list(va_items)
    te_recs = build_rec_list(test_items)

    rb, ctrl, train_log = train_exec_fdagnn_controller(tr_recs, va_recs, c_ref=c_ref, lam_eval=lam, epochs=25, seed=seed)

    # Evaluate all 6 methods on Held-Out Test
    m_data: Dict[str, Dict[str, List[float]]] = {
        m: {"score": [], "em": [], "tokens": [], "utility": [], "nodes": []}
        for m in ["Solo-Matched", "SC@3", "SC@5", "CogParallel-5", "EXEC-Base", "EXEC-FDAGNN"]
    }

    for r in te_recs:
        p = r["pool"]
        sc_all = [p["het_nodes"][0]] + p["sc_extra"]

        # Solo-Matched
        su = r["solo_score"] - lam * r["solo_tokens"] / c_ref
        m_data["Solo-Matched"]["score"].append(r["solo_score"])
        m_data["Solo-Matched"]["em"].append(r["solo_em"])
        m_data["Solo-Matched"]["tokens"].append(r["solo_tokens"])
        m_data["Solo-Matched"]["utility"].append(su)
        m_data["Solo-Matched"]["nodes"].append(1.0)

        # SC@3 & SC@5
        for k, name in [(3, "SC@3"), (5, "SC@5")]:
            sub = sc_all[:k]
            sc_k, em_k, _ = select_sc_pred_and_grade(benchmark, r["rec"], sub)
            tk_k = sum(int(n["total_tokens"]) for n in sub)
            m_data[name]["score"].append(sc_k)
            m_data[name]["em"].append(em_k)
            m_data[name]["tokens"].append(tk_k)
            m_data[name]["utility"].append(sc_k - lam * tk_k / c_ref)
            m_data[name]["nodes"].append(float(k))

        # CogParallel-5
        pu = r["panel_score"] - lam * r["panel_tokens"] / c_ref
        m_data["CogParallel-5"]["score"].append(r["panel_score"])
        m_data["CogParallel-5"]["em"].append(r["panel_em"])
        m_data["CogParallel-5"]["tokens"].append(r["panel_tokens"])
        m_data["CogParallel-5"]["utility"].append(pu)
        m_data["CogParallel-5"]["nodes"].append(float(r["panel_nodes"]))

        # EXEC-Base & EXEC-FDAGNN
        lp_v = extract_lp_vector(r["solo_lp_stats"])
        esc_base = rb.base_margin(lp_v, lam) >= 0.0
        esc_fdagnn, _, _ = ctrl.decide_escalate(
            rb, r["task_emb"], r["solo_role_emb"].unsqueeze(0), r["solo_resp_emb"].unsqueeze(0),
            torch.from_numpy(lp_v).unsqueeze(0), edges=[], lam=lam
        )
        for name, esc in [("EXEC-Base", esc_base), ("EXEC-FDAGNN", esc_fdagnn)]:
            if esc:
                m_data[name]["score"].append(r["panel_score"])
                m_data[name]["em"].append(r["panel_em"])
                m_data[name]["tokens"].append(r["panel_tokens"])
                m_data[name]["utility"].append(pu)
                m_data[name]["nodes"].append(float(r["panel_nodes"]))
            else:
                m_data[name]["score"].append(r["solo_score"])
                m_data[name]["em"].append(r["solo_em"])
                m_data[name]["tokens"].append(r["solo_tokens"])
                m_data[name]["utility"].append(su)
                m_data[name]["nodes"].append(1.0)

    solo_ems = m_data["Solo-Matched"]["em"]
    summaries: Dict[str, Any] = {}
    for m, d in m_data.items():
        prr = [1.0 if (s < 0.5 and e >= 0.5) else 0.0 for s, e in zip(solo_ems, d["em"])]
        ntr = [1.0 if (s >= 0.5 and e < 0.5) else 0.0 for s, e in zip(solo_ems, d["em"])]
        summaries[m] = {
            "score": float(np.mean(d["score"])),
            "em": float(np.mean(d["em"])),
            "avg_tokens": float(np.mean(d["tokens"])),
            "utility": float(np.mean(d["utility"])),
            "avg_nodes": float(np.mean(d["nodes"])),
            "solo_rate": float(np.mean([1.0 if n == 1.0 else 0.0 for n in d["nodes"]])),
            "prr_all": float(np.mean(prr)),
            "ntr_all": float(np.mean(ntr)),
        }

    print(f"\n=== [{benchmark}] N_test={len(te_recs)} | C_ref={c_ref:.1f} | tau*={train_log['tau_star_eval']} (ep {train_log['best_epoch']}) ===", flush=True)
    for m, s in summaries.items():
        print(
            f"  {m:15s} | Score={s['score']:.4f} | avgN={s['avg_nodes']:.2f} | Solo%={s['solo_rate']*100:5.1f}% | "
            f"tok={s['avg_tokens']:6.0f} | U={s['utility']:.4f} | PRR={s['prr_all']*100:4.1f}% NTR={s['ntr_all']*100:4.1f}%",
            flush=True,
        )

    return {
        "benchmark": benchmark,
        "n_test": len(te_recs),
        "c_ref": c_ref,
        "lam": lam,
        "train_log": train_log,
        "methods": summaries,
        "per_task_u": {m: d["utility"] for m, d in m_data.items()},
    }


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    role_descs = {"Knowlegable Expert": MMLU_ROLES["Knowlegable Expert"], **COGNITIVE_HELPER_ROLES}
    role_names = ["Knowlegable Expert"] + list(COGNITIVE_HELPER_ROLES.keys())

    encoder = FrozenMiniLMTokenEncoder()
    raw_role_embs = encoder.encode_role_descriptions([f"{r}: {role_descs[r].strip()}" for r in role_names]).cpu()
    solo_role_emb = raw_role_embs[0]

    all_doms: Dict[str, Any] = {}
    for bench in args.benchmarks:
        tr, va, te, pools = await ensure_domain_pools(
            benchmark=bench,
            out_dir=out_dir,
            llm_name=args.llm,
            concurrency=args.concurrency,
            encoder=encoder,
            role_descs=role_descs,
            role_names=role_names,
            raw_role_embs=raw_role_embs,
        )
        all_doms[bench] = evaluate_domain_v2(
            benchmark=bench,
            tr_items=tr,
            va_items=va,
            test_items=te,
            pools=pools,
            encoder=encoder,
            solo_role_emb=solo_role_emb,
            lam=args.lam,
            seed=args.seed,
        )

    # Compute Equal-Weight 5-Domain Macro-Average & Task-Cluster Bootstrap CIs
    methods = ["Solo-Matched", "SC@3", "SC@5", "CogParallel-5", "EXEC-Base", "EXEC-FDAGNN"]
    macro_u = {m: float(np.mean([all_doms[b]["methods"][m]["utility"] for b in args.benchmarks])) for m in methods}
    macro_sc = {m: float(np.mean([all_doms[b]["methods"][m]["score"] for b in args.benchmarks])) for m in methods}
    macro_n = {m: float(np.mean([all_doms[b]["methods"][m]["avg_nodes"] for b in args.benchmarks])) for m in methods}

    rng = np.random.default_rng(args.seed)
    n_boot = 2000
    macro_cis: Dict[str, Dict[str, Any]] = {}
    for target in ["EXEC-Base", "EXEC-FDAGNN"]:
        macro_cis[target] = {}
        for base in ["Solo-Matched", "SC@3", "SC@5", "CogParallel-5"]:
            boots = np.zeros(n_boot, dtype=np.float64)
            mean_diffs = []
            for b in args.benchmarks:
                d = np.asarray(all_doms[b]["per_task_u"][target]) - np.asarray(all_doms[b]["per_task_u"][base])
                mean_diffs.append(float(d.mean()))
                idx = rng.integers(0, len(d), size=(n_boot, len(d)))
                boots += d[idx].mean(axis=1) / float(len(args.benchmarks))
            macro_cis[target][f"vs_{base}"] = {
                "mean_diff": float(np.mean(mean_diffs)),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
            }

    summary = {
        "benchmarks": args.benchmarks,
        "lam": args.lam,
        "seed": args.seed,
        "macro_utility": macro_u,
        "macro_score": macro_sc,
        "macro_avg_nodes": macro_n,
        "macro_bootstrap_cis": macro_cis,
        "domains": {b: {k: v for k, v in d.items() if k != "per_task_u"} for b, d in all_doms.items()},
    }
    out_file = out_dir / "five_domain_summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ 5-DOMAIN MACRO-AVERAGE SUMMARY ================", flush=True)
    for m in methods:
        print(f"  {m:15s} | MacroScore={macro_sc[m]:.4f} | MacroAvgN={macro_n[m]:.2f} | MacroU={macro_u[m]:.4f}", flush=True)
    print("\nBootstrap 95% CIs (Macro Utility):", flush=True)
    print(json.dumps(macro_cis, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-04 Full 5-Domain EXEC-MU-ARG v2 Runner")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["hotpotqa", "mmlu_pro", "aqua", "humaneval_plus", "mbpp_plus"],
    )
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "results/exec_mu_arg_v2"))
    parser.add_argument("--llm", type=str, default="qwen-flash")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
