"""Zero-API 5-Domain Ablation & Pareto Curve Evaluation for EXP-05 (996 Held-Out Tasks).

Evaluates on cached results/exp05_cascade/{hotpotqa,mmlu_pro,aqua,humaneval_plus,mbpp_plus}/cascade_pools.jsonl:
  1. EXP05-Cascade (Full)         : logprobs + length + 1->2(agree)->3+Verifier + public doctest
  2. w/o 2-node Early-Agree       : 1 -> 3+Verifier directly (no 2-node early exit)
  3. w/o logprobs (len-only)      : zero out logprob features, keep length only
  4. w/o Verifier                 : majority vote at step 3 instead of multi-parent verifier
  5. w/o Public Doctest           : disable public >>> doctest escalation & selection on code
  6. w/o Early-Stop (FullCascade) : always escalate all tasks (no Solo early-stop)
  7. + F-DAGNN Residual           : attach zero-init ExecFDAGNNController (F-DAGNN + OrthoCov + LambdaAdaLN)
  Plus Solo-Matched, matched-budget Rand@K, and lambda in {0.0, 0.02, 0.05, 0.10, 0.15} Pareto sweep.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_exec_mu_arg_5domain import (
    get_embed_text,
    load_benchmark,
    make_task_id,
    select_sc_pred_and_grade,
)
from experiment.run_pilot_stage_a import MMLU_ROLES
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.exec_mu_arg import (
    COGNITIVE_HELPER_ROLES,
    extract_lp_vector,
    fit_calibrated_risk_base,
    train_exec_fdagnn_controller,
)
from prefix_mu_arg.model import FrozenMiniLMTokenEncoder


def eval_cascade_variant(
    benchmark: str,
    rec: Dict[str, Any],
    pool: Dict[str, Any],
    esc: bool,
    use_early_agree2: bool = True,
    use_verifier: bool = True,
    use_doctest: bool = True,
) -> Tuple[float, int, float]:
    nodes = pool["nodes"]
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    s0 = nodes[0]
    if not esc:
        return float(s0["score"]), int(s0["total_tokens"]), 1.0

    s1 = nodes[1]
    tok2 = int(s0["total_tokens"]) + int(s1["total_tokens"])
    if use_early_agree2:
        if is_code:
            if (not use_doctest or (s0["public_ok"] and s1["public_ok"])) and s0["norm_pred"] == s1["norm_pred"]:
                return float(s0["score"]), tok2, 2.0
        else:
            if s0["norm_pred"] == s1["norm_pred"]:
                return float(s0["score"]), tok2, 2.0

    s2 = nodes[2]
    tok3 = tok2 + int(s2["total_tokens"])
    if is_code:
        if use_doctest:
            passing = [c for c in nodes if c["syntax_ok"] and c["public_ok"]]
            if passing:
                best_c = max(passing, key=lambda c: c["lp_stats"]["mean_lp"])
                return float(best_c["score"]), tok3, 3.0
        if use_verifier and pool["ver3"] is not None:
            vr3 = pool["ver3"]
            return float(vr3["score"]), tok3 + int(vr3["total_tokens"]), 4.0
        sc3, _, _ = select_sc_pred_and_grade(benchmark, rec, nodes)
        return sc3, tok3, 3.0

    norms3 = [n["norm_pred"] for n in nodes]
    if len(set(norms3)) == 1:
        return float(s0["score"]), tok3, 3.0
    if use_verifier and pool["ver3"] is not None:
        vr3 = pool["ver3"]
        return float(vr3["score"]), tok3 + int(vr3["total_tokens"]), 4.0
    sc3, _, _ = select_sc_pred_and_grade(benchmark, rec, nodes)
    return sc3, tok3, 3.0


def main() -> None:
    benches = ["hotpotqa", "mmlu_pro", "aqua", "humaneval_plus", "mbpp_plus"]
    lam_eval = 0.05
    lam_pareto = [0.0, 0.02, 0.05, 0.10, 0.15]

    role_descs = {"Knowlegable Expert": MMLU_ROLES["Knowlegable Expert"], **COGNITIVE_HELPER_ROLES}
    encoder = FrozenMiniLMTokenEncoder()
    solo_role_emb = encoder.encode_role_descriptions([f"Knowlegable Expert: {role_descs['Knowlegable Expert'].strip()}"])[0].cpu()

    variant_names = [
        "Solo-Matched",
        "EXP05-Cascade (Full)",
        "w/o 2-node Early-Agree",
        "w/o logprobs (len-only)",
        "w/o Verifier",
        "w/o Public Doctest",
        "w/o Early-Stop (FullCascade-3)",
        "+ F-DAGNN Residual (EXEC-FDAGNN)",
        "Rand@K (Matched Budget)",
    ]

    per_domain: Dict[str, Dict[str, Any]] = {}
    pareto_by_lam: Dict[str, Dict[str, List[float]]] = {
        str(lp): {"sc": [], "u": [], "n": [], "tok": []} for lp in lam_pareto
    }

    for b in benches:
        ds, _ = load_benchmark(b)
        tv_items = [{"task_id": make_task_id(b, r, i), "rec": r} for i, r in enumerate(ds[:40])]
        tr_items, va_items = group_split_by_task_id(tv_items, val_ratio=0.2, seed=42)
        te_items = [{"task_id": make_task_id(b, r, 40 + i), "rec": r} for i, r in enumerate(ds[40:])]
        is_code = b in ("humaneval_plus", "mbpp_plus")

        pools = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in (REPO_ROOT / f"results/exp05_cascade/{b}/cascade_pools.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }

        c_ref = float(np.mean([eval_cascade_variant(b, x["rec"], pools[x["task_id"]], True)[1] for x in tv_items]))

        def make_tv_recs(items, zero_lp=False, use_ea2=True, use_ver=True, use_doc=True, with_embs=False):
            out = []
            for x in items:
                p = pools[x["task_id"]]
                s0 = p["nodes"][0]
                psc, ptk, _ = eval_cascade_variant(b, x["rec"], p, True, use_ea2, use_ver, use_doc)
                lp = dict(s0["lp_stats"])
                if zero_lp:
                    for k in ("mean_lp", "p05_lp", "ans_lp", "ans_entropy", "ans_margin"):
                        lp[k] = 0.0
                row = {
                    "task_id": x["task_id"],
                    "solo_lp_stats": lp,
                    "solo_score": float(s0["score"]),
                    "solo_em": float(s0["em"]),
                    "solo_tokens": int(s0["total_tokens"]),
                    "panel_score": psc,
                    "panel_tokens": ptk,
                }
                if with_embs:
                    h_tok, m_x = encoder.encode_task_tokens(get_embed_text(b, x["rec"]))
                    h_tok, m_x = h_tok.cpu(), m_x.cpu()
                    row["task_emb"] = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
                    row["solo_role_emb"] = solo_role_emb
                    row["solo_resp_emb"] = encoder.encode_role_descriptions([s0["text"][:1000]])[0].cpu()
                out.append(row)
            return out

        rb_full = fit_calibrated_risk_base(make_tv_recs(tv_items), c_ref=c_ref, reg_c=0.5, seed=42)
        rb_noea2 = fit_calibrated_risk_base(make_tv_recs(tv_items, use_ea2=False), c_ref=c_ref, reg_c=0.5, seed=42)
        rb_nolp = fit_calibrated_risk_base(make_tv_recs(tv_items, zero_lp=True), c_ref=c_ref, reg_c=0.5, seed=42)
        rb_nover = fit_calibrated_risk_base(make_tv_recs(tv_items, use_ver=False), c_ref=c_ref, reg_c=0.5, seed=42)
        rb_nodoc = fit_calibrated_risk_base(make_tv_recs(tv_items, use_doc=False), c_ref=c_ref, reg_c=0.5, seed=42)

        tr_emb = make_tv_recs(tr_items, with_embs=True)
        va_emb = make_tv_recs(va_items, with_embs=True)
        te_emb = make_tv_recs(te_items, with_embs=True)
        rb_gnn, ctrl_gnn, _ = train_exec_fdagnn_controller(tr_emb, va_emb, c_ref=c_ref, lam_eval=lam_eval, epochs=25, seed=42)

        def run_eval(rb, use_ea2=True, use_ver=True, use_doc=True, zero_lp=False, always_esc=False, never_esc=False, use_gnn=False, lam_v=lam_eval):
            scs, toks, ns, us, escs = [], [], [], [], []
            for idx, x in enumerate(te_items):
                p = pools[x["task_id"]]
                s0 = p["nodes"][0]
                lp = dict(s0["lp_stats"])
                if zero_lp:
                    for k in ("mean_lp", "p05_lp", "ans_lp", "ans_entropy", "ans_margin"):
                        lp[k] = 0.0
                if never_esc:
                    esc = False
                elif always_esc:
                    esc = True
                else:
                    force_doc = is_code and use_doc and (not s0["public_ok"])
                    if use_gnn:
                        r_e = te_emb[idx]
                        esc_g, _, _ = ctrl_gnn.decide_escalate(
                            rb_gnn, r_e["task_emb"], r_e["solo_role_emb"].unsqueeze(0), r_e["solo_resp_emb"].unsqueeze(0),
                            torch.from_numpy(extract_lp_vector(lp)).unsqueeze(0), edges=[], lam=lam_v
                        )
                        esc = force_doc or esc_g
                    else:
                        esc = force_doc or (rb.base_margin(extract_lp_vector(lp), lam_v) >= 0.0)
                escs.append(1.0 if esc else 0.0)
                sc, tk, nn = eval_cascade_variant(b, x["rec"], p, esc, use_ea2, use_ver, use_doc)
                scs.append(sc); toks.append(tk); ns.append(nn); us.append(sc - lam_v * tk / c_ref)
            return {
                "score": float(np.mean(scs)),
                "tokens": float(np.mean(toks)),
                "avg_nodes": float(np.mean(ns)),
                "utility": float(np.mean(us)),
                "esc_rate": float(np.mean(escs)),
                "per_u": us,
                "per_sc": scs,
                "per_tok": toks,
                "per_n": ns,
            }

        solo_r = run_eval(rb_full, never_esc=True)
        full_r = run_eval(rb_full)
        noea2_r = run_eval(rb_noea2, use_early_agree2=False) if False else run_eval(rb_noea2, use_ea2=False)
        nolp_r = run_eval(rb_nolp, zero_lp=True)
        nover_r = run_eval(rb_nover, use_ver=False)
        nodoc_r = run_eval(rb_nodoc, use_doc=False)
        alw_r = run_eval(rb_full, always_esc=True)
        gnn_r = run_eval(rb_gnn, use_gnn=True)

        p_rand = full_r["esc_rate"]
        rand_r = {
            "score": (1.0 - p_rand) * solo_r["score"] + p_rand * alw_r["score"],
            "tokens": (1.0 - p_rand) * solo_r["tokens"] + p_rand * alw_r["tokens"],
            "avg_nodes": (1.0 - p_rand) * solo_r["avg_nodes"] + p_rand * alw_r["avg_nodes"],
            "utility": (1.0 - p_rand) * solo_r["utility"] + p_rand * alw_r["utility"],
            "esc_rate": p_rand,
        }

        per_domain[b] = {
            "c_ref": c_ref,
            "Solo-Matched": {k: v for k, v in solo_r.items() if not k.startswith("per_")},
            "EXP05-Cascade (Full)": {k: v for k, v in full_r.items() if not k.startswith("per_")},
            "w/o 2-node Early-Agree": {k: v for k, v in noea2_r.items() if not k.startswith("per_")},
            "w/o logprobs (len-only)": {k: v for k, v in nolp_r.items() if not k.startswith("per_")},
            "w/o Verifier": {k: v for k, v in nover_r.items() if not k.startswith("per_")},
            "w/o Public Doctest": {k: v for k, v in nodoc_r.items() if not k.startswith("per_")},
            "w/o Early-Stop (FullCascade-3)": {k: v for k, v in alw_r.items() if not k.startswith("per_")},
            "+ F-DAGNN Residual (EXEC-FDAGNN)": {k: v for k, v in gnn_r.items() if not k.startswith("per_")},
            "Rand@K (Matched Budget)": rand_r,
        }

        for lp_v in lam_pareto:
            pr = run_eval(rb_full, lam_v=lp_v)
            pareto_by_lam[str(lp_v)]["sc"].append(pr["score"])
            pareto_by_lam[str(lp_v)]["u"].append(pr["utility"])
            pareto_by_lam[str(lp_v)]["n"].append(pr["avg_nodes"])
            pareto_by_lam[str(lp_v)]["tok"].append(pr["tokens"])

    macro_abl = {}
    print("\n=== EXP-05 5-DOMAIN MACRO-AVERAGE ABLATION TABLE (996 Held-Out Tasks, lam=0.05) ===")
    print(f"{'Variant':34s} | {'MacroScore':10s} | {'MacroAvgN':9s} | {'MacroTok':8s} | {'MacroU':8s}")
    print("-" * 82)
    for v in variant_names:
        msc = float(np.mean([per_domain[b][v]["score"] for b in benches]))
        mn = float(np.mean([per_domain[b][v]["avg_nodes"] for b in benches]))
        mt = float(np.mean([per_domain[b][v]["tokens"] for b in benches]))
        mu = float(np.mean([per_domain[b][v]["utility"] for b in benches]))
        macro_abl[v] = {"score": msc, "avg_nodes": mn, "tokens": mt, "utility": mu}
        print(f"{v:34s} | {msc*100:9.2f}% | {mn:9.2f} | {mt:8.0f} | {mu:8.4f}")

    macro_pareto = {}
    print("\n=== EXP-05 5-DOMAIN PARETO CURVE (lambda sweep, 0 API calls) ===")
    for lp_v in lam_pareto:
        d = pareto_by_lam[str(lp_v)]
        macro_pareto[str(lp_v)] = {
            "score": float(np.mean(d["sc"])),
            "avg_nodes": float(np.mean(d["n"])),
            "tokens": float(np.mean(d["tok"])),
            "utility": float(np.mean(d["u"])),
        }
        p = macro_pareto[str(lp_v)]
        print(f"  lam={lp_v:4.2f} | MacroScore={p['score']*100:6.2f}% | MacroAvgN={p['avg_nodes']:.2f} | MacroTok={p['tokens']:6.0f} | MacroU={p['utility']:.4f}")

    out_path = REPO_ROOT / "results/exp05_cascade/exp05_ablations.json"
    out_path.write_text(
        json.dumps({"macro_ablations": macro_abl, "macro_pareto": macro_pareto, "per_domain": per_domain}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
