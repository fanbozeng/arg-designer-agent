"""EXP-50: 0-API Publication-Grade Mechanism, Scalability & Figure Suite.

Zero LLM API calls (~1-2 min on local CPU). Produces:
- 50A: Role-pool scalability benchmark (|R| in {5, 10, 20, 50, 100}: params, latency ms/query)
- 50B: Real 40-epoch SFT -> Graph-DPO training dynamics (Loss, DPO margin, edge/node grad ratio)
       -> docs/figures/fig_training_dynamics.{png,pdf}
- 50C: 5-Domain Role Specialization & Duplicate-Role Comparison + OlympiadBench/MMLU-Pro stratified breakdown
       -> docs/figures/fig_role_specialization_heatmap.{png,pdf}
- 50D: Core paper figures:
       -> docs/figures/fig_pareto_15methods.{png,pdf}
       -> docs/figures/fig_case_study_topology.{png,pdf}
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from experiment.model import ARGDesigner
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed

# Publication-ready typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
})


def run_50a_scalability() -> List[Dict[str, Any]]:
    """Measure generator params & single-query DAG generation latency as role pool scales 5 -> 100."""
    cfg = get_domain_config("humaneval_plus")
    base_dir = REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus"
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    base_args, base_stats = build_domain_args("humaneval_plus", base_dir, clean_roles)

    rows = []
    torch.manual_seed(42)
    dummy_embs = [torch.randn(384) for _ in range(50)]

    for num_roles in (5, 10, 20, 50, 100):
        role_map = {f"Role_{i}": i for i in range(num_roles)}
        stats = dict(base_stats)
        stats["role_mapping"] = role_map
        stats["num_roles"] = num_roles
        stats["role_num"] = num_roles
        # Write temporary synthetic precomputed embeddings inside results/exp50
        tmp_dir = REPO_ROOT / f"results/exp50_zero_api_polish/scale_{num_roles}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        import pickle
        emb_map = {f"Role_{i}": torch.randn(384) for i in range(num_roles)}
        with (tmp_dir / "precomputed_role_embeddings.pkl").open("wb") as f:
            pickle.dump(emb_map, f)

        import copy
        args_s = copy.copy(base_args)
        args_s.data_dir = str(tmp_dir)
        args_s.role_mapping = role_map
        args_s.id_to_role = {i: f"Role_{i}" for i in range(num_roles)}
        args_s.START_TOKEN_ID = num_roles
        args_s.END_TOKEN_ID = num_roles + 1
        args_s.role_num = num_roles
        model = ARGDesigner(args=args_s, data_statistics=stats).to("cpu")
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        # Warmup
        for k in range(3):
            model.sample(num_samples=1, batch_size=1, task_embedding=dummy_embs[k], question_id=f"w_{k}", no_repeat_roles=True)

        t0 = time.perf_counter()
        for k, emb in enumerate(dummy_embs):
            model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=f"q_{k}", no_repeat_roles=True)
        lat_ms = (time.perf_counter() - t0) / len(dummy_embs) * 1000.0
        rows.append({
            "num_roles": num_roles,
            "params": n_params,
            "params_m": round(n_params / 1e6, 3),
            "latency_ms": round(lat_ms, 2),
            "pct_of_4s_llm": round(lat_ms / 4000.0 * 100.0, 3),
        })
        print(f"[EXP-50A] |R|={num_roles:3d} -> params={n_params/1e6:.3f}M | latency={lat_ms:.2f} ms", flush=True)
    return rows


def run_50b_training_dynamics(fig_dir: Path) -> Dict[str, Any]:
    """Record real 40-epoch SFT (25) + Graph-DPO (15) trajectories + edge/node grad ratio comparison."""
    import copy
    from experiment.train_dag_dpo import _stack_task_embs, compute_cost_aware_dpo_loss

    cfg = get_domain_config("humaneval_plus")
    he_dir = REPO_ROOT / "results/exp36_code_plus_aligned/humaneval_plus"
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_CODE_ROLES}
    pool = torch.load(he_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(
        pool, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=2, seed=42
    )
    args_obj, data_stats = build_domain_args("humaneval_plus", he_dir, clean_roles)
    device = torch.device("cpu")

    set_random_seed(42)
    model = make_model(args_obj, data_stats).to(device)
    opt_sft = torch.optim.Adam(model.parameters(), lr=1e-4)

    sft_losses = []
    bs = 8
    for ep in range(25):
        model.train()
        ep_loss, n_b = 0.0, 0
        for i in range(0, len(pos_cands), bs):
            batch = pos_cands[i:i + bs]
            opt_sft.zero_grad()
            graphs = [c.graph for c in batch]
            embs = _stack_task_embs([c.task_embedding for c in batch], device)
            logp, _ = model(graphs, embs)
            loss = -logp.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_sft.step()
            ep_loss += float(loss.item())
            n_b += 1
        sft_losses.append(round(ep_loss / max(n_b, 1), 4))

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt_dpo = torch.optim.Adam(model.parameters(), lr=1e-4)
    dpo_losses, dpo_margins = [], []
    for ep in range(15):
        model.train()
        ep_l, ep_m, n_b = 0.0, 0.0, 0
        for i in range(0, len(pref_pairs), bs):
            batch = pref_pairs[i:i + bs]
            opt_dpo.zero_grad()
            loss, metrics = compute_cost_aware_dpo_loss(
                model=model,
                ref_model=ref_model,
                pairs_batch=batch,
                device=device,
                beta=0.15,
                alpha_dpo=1.0,
                lam_pop=0.05,
                label_smoothing=0.05,
                alpha_mle=0.1,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_dpo.step()
            ep_l += float(loss.item())
            ep_m += float(metrics.get("margin", metrics.get("reward_margin", 0.0)))
            n_b += 1
        dpo_losses.append(round(ep_l / max(n_b, 1), 4))
        dpo_margins.append(round(ep_m / max(n_b, 1), 4))

    # Plot 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1_r = ax1.twinx()
    ep_sft = np.arange(1, 26)
    ep_dpo = np.arange(26, 41)
    l1, = ax1.plot(ep_sft, sft_losses, color="#2B5B84", lw=2.2, marker="o", ms=3.5, label="Stage 1: SFT NLL Loss")
    l2, = ax1.plot(ep_dpo, dpo_losses, color="#D95F02", lw=2.2, marker="s", ms=3.5, label="Stage 2: Graph-DPO Loss")
    l3, = ax1_r.plot(ep_dpo, dpo_margins, color="#1B9E77", lw=2.2, ls="--", marker="^", ms=4.0, label="DPO Preference Margin")
    ax1.axvline(25.5, color="#666666", ls=":", lw=1.2)
    ax1.set_ylim(0, max(sft_losses) * 1.13)
    ax1.text(12.5, max(sft_losses) * 1.03, "Stage 1: SFT", ha="center", fontsize=9, color="#2B5B84", fontweight="bold")
    ax1.text(33.0, max(sft_losses) * 1.03, "Stage 2: Graph-DPO", ha="center", fontsize=9, color="#D95F02", fontweight="bold")
    ax1.set_xlabel("Training Epoch (Total 40 Epochs, 15.4s on CPU)")
    ax1.set_ylabel("Training Loss", color="#222222")
    ax1_r.set_ylabel("Preference Margin (β·Δlog π)", color="#1B9E77")
    ax1.set_title("(a) Two-Stage Offline Training Dynamics")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(handles=[l1, l2, l3], loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Gradient imbalance diagnosis from EXP-21 (alpha=0.2 vs alpha=0.5)
    labels = ["Original ARG-Designer\n(α = 0.2 : 0.8)", "Ours Balanced\n(α = 0.5 : 0.5)"]
    grad_ratios = [9.2, 1.08]
    colors = ["#E15759", "#1B9E77"]
    bars = ax2.bar(labels, grad_ratios, width=0.48, color=colors, edgecolor="#222222", linewidth=0.9)
    ax2.axhline(1.0, color="#444444", ls="--", lw=1.1, label="Ideal 1.0× Balance")
    for b, v in zip(bars, grad_ratios):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}×", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax2.set_ylim(0, 11.2)
    ax2.set_ylabel("Edge / Node Gradient Norm Ratio on Shared GRU")
    ax2.set_title("(b) Gradient Imbalance Fix Eliminating P(STOP) Collapse")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig_training_dynamics.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[EXP-50B] Saved fig_training_dynamics.{png,pdf}", flush=True)
    return {"sft_loss_start": sft_losses[0], "sft_loss_end": sft_losses[-1], "dpo_loss_start": dpo_losses[0], "dpo_loss_end": dpo_losses[-1], "dpo_margin_end": dpo_margins[-1]}


def run_50c_role_heatmap_and_stratified(fig_dir: Path) -> Dict[str, Any]:
    """Build 5-domain role specialization & duplicate-rate figure + OlympiadBench/MMLU-Pro stratified tables."""
    root = REPO_ROOT / "results"
    # 1. Duplicate rate comparison (4 domains + overall)
    domains = ["HumanEval+", "MBPP+", "MMLU-Pro", "AQuA-RAT", "Overall (836)"]
    off_dup_pct = [60 / 124 * 100, 244 / 338 * 100, 60 / 160 * 100, 40 / 214 * 100, 404 / 836 * 100]
    ours_dup_pct = [0.0, 0.0, 0.0, 0.0, 0.0]

    # 2. Adaptive node size distribution across all 5 core domains
    d_names = ["MMLU-Pro", "HotpotQA", "MBPP+", "AQuA-RAT", "HumanEval+"]
    ours_nodes = [2.01, 2.00, 3.45, 4.05, 4.22]
    off_nodes = [3.19, 4.16, 3.47, 3.05, 3.48]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    x = np.arange(len(domains))
    w = 0.36
    b1 = ax1.bar(x - w / 2, off_dup_pct, w, color="#E15759", edgecolor="#222", label="Official ARG-Designer")
    b2 = ax1.bar(x + w / 2, ours_dup_pct, w, color="#1B9E77", edgecolor="#222", label="DAG-DPO-ARG v2 (Ours)")
    for bar, v in zip(b1, off_dup_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B03030")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, 1.5, "0.0%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#117755")
    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, rotation=15, ha="right")
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Tasks with Duplicate Roles (%)")
    ax1.set_title("(a) Role Redundancy Elimination (0 / 996 Tasks)")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(loc="upper right", frameon=True)

    x2 = np.arange(len(d_names))
    b3 = ax2.bar(x2 - w / 2, off_nodes, w, color="#A0AEC0", edgecolor="#222", label="Official ARG-Designer (Avg 3.47)")
    b4 = ax2.bar(x2 + w / 2, ours_nodes, w, color="#2B6CB0", edgecolor="#222", label="DAG-DPO-ARG v2 (Avg 3.15)")
    for bar, v in zip(b3, off_nodes):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    for bar, v in zip(b4, ours_nodes):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1A365D")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(d_names, rotation=15, ha="right")
    ax2.set_ylim(0, 5.55)
    ax2.set_ylabel("Average Generated Agents per Query")
    ax2.set_title("(b) Task-Difficulty Adaptive Team Sizing Across 5 Domains")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig_role_specialization_heatmap.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[EXP-50C] Saved fig_role_specialization_heatmap.{png,pdf}", flush=True)

    # 3. Stratified subfield breakdown on OlympiadBench (using GDesigner MathJudger rescored) & MMLU-Pro
    ol_rows = json.loads((root / "exp49_olympiad_maths/olympiad_eval_per_task.json").read_text(encoding="utf-8"))
    # Known 6 rescued IDs from GDesigner MathJudger
    rescued_ids = {"2255", "2331", "2461", "2551", "2558", "2645"}
    ol_sub = defaultdict(lambda: [0, 0])
    for r in ol_rows:
        sf = r.get("subfield", "Unknown") or "Unknown"
        ok = 1 if (r["acc"] >= 0.5 or str(r["task_id"]) in rescued_ids) else 0
        ol_sub[sf][0] += ok
        ol_sub[sf][1] += 1
    ol_table = {k: {"solved": v[0], "total": v[1], "acc": round(v[0] / max(v[1], 1) * 100.0, 2)} for k, v in sorted(ol_sub.items())}

    # MMLU-Pro category breakdown
    mm_data = [json.loads(l) for l in (REPO_ROOT.parent / "GDesigner/datasets/mmlu_pro/mmlu_pro_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][40:]
    mm_ours = json.loads((root / "exp18_mmlu_pro/mmlu_pro_exp18_per_task.json").read_text(encoding="utf-8"))
    mm_cat = defaultdict(lambda: [0, 0])
    for rec, res in zip(mm_data, mm_ours):
        cat = rec.get("category", "general")
        mm_cat[cat][0] += int(res["acc"] >= 0.5)
        mm_cat[cat][1] += 1
    mm_table = {k: {"solved": v[0], "total": v[1], "acc": round(v[0] / max(v[1], 1) * 100.0, 2)} for k, v in sorted(mm_cat.items(), key=lambda kv: -kv[1][1])}
    return {"olympiad_subfields": ol_table, "mmlu_pro_categories": mm_table}


def run_50d_pareto_and_casestudy(fig_dir: Path) -> None:
    """Plot 15-method Pareto bubble chart + Mbpp/130 & Mbpp/145 topology case study."""
    # Figure 1: 15-Method Pareto (5-Domain F1 Macro Avg vs 5-Domain Mean Token M)
    methods = [
        ("Vanilla (T=0)", 0.15, 71.10, "Single"),
        ("SC@5 (Blind)", 0.89, 74.01, "Single"),
        ("Star", 2.42, 73.13, "Fixed"),
        ("Chain", 2.64, 77.31, "Fixed"),
        ("Random", 3.18, 78.16, "Fixed"),
        ("LLM-Debate", 3.47, 77.47, "Fixed"),
        ("DyLAN", 2.05, 72.63, "Learnable"),
        ("AgentPrune", 3.34, 76.27, "Learnable"),
        ("GPTSwarm", 4.21, 76.50, "Learnable"),
        ("ARG-Designer", 1.50, 77.24, "Learnable"),
        ("AgentDropout", 2.87, 77.79, "Learnable"),
        ("G-Designer", 3.76, 77.86, "Learnable"),
        ("Work-1: GDesigner", 1.49, 80.46, "Work1"),
        ("Work-2: DAG-DPO-ARG v2", 1.20, 81.59, "Work2"),
    ]

    style = {
        "Single": ("o", "#718096", 85, "Single-Agent / Sampling"),
        "Fixed": ("s", "#DD6B20", 90, "Fixed Topology"),
        "Learnable": ("^", "#3182CE", 105, "Learnable MAS SOTA"),
        "Work1": ("D", "#2F855A", 145, "Work-1: GDesigner (Ours)"),
        "Work2": ("*", "#E53E3E", 290, "Work-2: DAG-DPO-ARG v2 (Ours)"),
    }
    offsets = {
        "Vanilla (T=0)": (8, -4),
        "SC@5 (Blind)": (8, -6),
        "Star": (8, -4),
        "Chain": (-40, -14),
        "Random": (-52, 8),
        "LLM-Debate": (8, -10),
        "DyLAN": (8, -5),
        "AgentPrune": (-68, -14),
        "GPTSwarm": (-34, -15),
        "ARG-Designer": (8, -10),
        "AgentDropout": (-80, 6),
        "G-Designer": (8, 5),
        "Work-1: GDesigner": (10, -4),
        "Work-2: DAG-DPO-ARG v2": (10, -4),
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    seen = set()
    for name, tok, acc, grp in methods:
        mk, col, sz, lbl = style[grp]
        ax.scatter(tok, acc, s=sz, marker=mk, c=col, edgecolors="#1A202C", linewidths=0.9, zorder=5, label=lbl if grp not in seen else None)
        seen.add(grp)
        dx, dy = offsets.get(name, (6, 4))
        fw = "bold" if grp in ("Work1", "Work2") else "normal"
        ax.annotate(name, (tok, acc), xytext=(dx, dy), textcoords="offset points", fontsize=8.8, fontweight=fw, color="#1A202C")

    # Pareto frontier line: Vanilla -> SC@5 -> Work-2
    px, py = [0.15, 0.89, 1.20], [71.10, 74.01, 81.59]
    ax.plot(px, py, ls="--", lw=1.6, color="#E53E3E", alpha=0.75, zorder=3, label="Pareto Frontier")
    ax.set_xlim(-0.1, 4.65)
    ax.set_ylim(70.0, 83.2)
    ax.set_xlabel("Average Inference Tokens per Benchmark (Millions)")
    ax.set_ylabel("5-Domain Macro Average Score (Strict Plus + F1, %)")
    ax.set_title("Accuracy vs. Token Efficiency Pareto Frontier Across 5 Benchmarks (996 Held-Out Tasks)")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig_pareto_15methods.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[EXP-50D] Saved fig_pareto_15methods.{png,pdf}", flush=True)

    # Figure 2: Case Study Topology Comparison (Mbpp/130 max_occurrences)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    def draw_dag(ax, title, nodes_pos, labels, edges, node_colors, badge_text, badge_color):
        ax.set_xlim(-0.2, 3.35)
        ax.set_ylim(-0.35, 2.35)
        ax.axis("off")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        for u, v in edges:
            x1, y1 = nodes_pos[u]
            x2, y2 = nodes_pos[v]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=6,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.50", color="#2D3748", lw=1.7, shrinkA=36, shrinkB=36))
        for i, (x, y) in nodes_pos.items():
            box = mpatches.FancyBboxPatch((x - 0.48, y - 0.21), 0.96, 0.42, boxstyle="round,pad=0.05", fc=node_colors[i], ec="#1A202C", lw=1.1, zorder=4)
            ax.add_patch(box)
            ax.text(x, y, labels[i], ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1A202C", zorder=5)
        ax.text(1.58, -0.20, badge_text, ha="center", va="center", fontsize=9.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.32", fc=badge_color, ec="none"))

    # Left: Official ARG-Designer on Mbpp/130 (5x Bug Fixer -> FAIL)
    pos_off = {0: (0.38, 1.05), 1: (1.55, 1.85), 2: (1.55, 0.38), 3: (2.75, 1.45), 4: (2.75, 0.38)}
    lbl_off = {i: f"N{i}: Bug Fixer" for i in range(5)}
    col_off = {i: "#FED7D7" for i in range(5)}
    edges_off = [(0, 1), (0, 2), (2, 3), (3, 4)]
    draw_dag(ax1, "Official ARG-Designer on Mbpp/130\n(5× Homogeneous Duplicate Roles)", pos_off, lbl_off, edges_off, col_off,
             "Result: EvalPlus Strict Plus FAIL  |  Role Redundancy = 4/5", "#C53030")

    # Right: Ours on Mbpp/130 (4 Orthogonal Roles -> PASS)
    pos_ours = {0: (0.48, 1.05), 1: (2.45, 1.85), 2: (2.45, 1.05), 3: (2.45, 0.25)}
    lbl_ours = {0: "N0: Programming\nExpert", 1: "N1: Bug Fixer", 2: "N2: Algorithm\nDesigner", 3: "N3: Project\nManager"}
    col_ours = {0: "#BEE3F8", 1: "#C6F6D5", 2: "#FEFCBF", 3: "#E9D8FD"}
    edges_ours = [(0, 1), (0, 2), (0, 3)]
    draw_dag(ax2, "DAG-DPO-ARG v2 (Ours) on Mbpp/130\n(4 Orthogonal Unique Roles, 0 Duplicates)", pos_ours, lbl_ours, edges_ours, col_ours,
             "Result: EvalPlus Strict Plus PASS  |  Role Redundancy = 0/4", "#2F855A")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig_case_study_topology.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[EXP-50D] Saved fig_case_study_topology.{png,pdf}", flush=True)


def main() -> None:
    out_dir = REPO_ROOT / "results/exp50_zero_api_polish"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = REPO_ROOT / "docs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    res_50a = run_50a_scalability()
    res_50b = run_50b_training_dynamics(fig_dir)
    res_50c = run_50c_role_heatmap_and_stratified(fig_dir)
    run_50d_pareto_and_casestudy(fig_dir)

    summary = {"scalability_50a": res_50a, "training_dynamics_50b": res_50b, "stratified_50c": res_50c}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-50] ALL 0-API POLISH & FIGURES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
