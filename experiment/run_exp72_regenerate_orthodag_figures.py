"""EXP-72: Unified Zero-API Publication Figure Suite for Work 2 (`OrthoDAG`).

Aesthetic Specification (User-Approved):
- Fig 3 (`fig_pareto_mas_per_dataset`): Preserves the clean TopoDIM-style pastel bubble chart
  (zero OFA-MAS, `OrthoDAG (Ours)`).
- Figs 4-10: Upgraded to authentic **Nature / NPG Journal Classic** color palette
  (`#E64B35` NPG Red, `#3C5488` NPG Navy, `#4DBBD5` NPG Sky, `#8491B4` NPG Slate,
   `#00A087` NPG Emerald Teal, `#F39B7F` NPG Salmon), clean sans-serif typography
  (`Helvetica Neue / Arial / DejaVu Sans`), borderless left-aligned top-conference titles
  (zero peach title stickers), crisp white bar edges, and subtle dashed grids.

Zero LLM API calls (~20s CPU total, including real 40-epoch SFT -> Bal-GraphDPO curve).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

FIG_DIR = REPO_ROOT / "docs/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean Nature / NPG Sans-Serif RC Style (Figs 4-10)
NPG_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "savefig.dpi": 300,
}

# Nature Publishing Group (NPG) Classic Palette (Option B)
NPG_RED = "#E64B35"        # Primary OrthoDAG accent
NPG_RED_DARK = "#B02A1A"   # Bold text emphasis for Ours
NPG_SALMON = "#F39B7F"     # Secondary/light accent for Ours (Clean / Zero-shot / Seed)
NPG_NAVY = "#3C5488"       # Primary baseline / Stage 1 / w/o TopoCov
NPG_SKY = "#4DBBD5"        # w/o Bal-GraphDPO / Highlight secondary
NPG_SLATE = "#8491B4"      # Muted baseline / w/o LexPref-Pool / Light contrast
NPG_TEAL = "#00A087"       # w/o OrthoMask / Preference Margin / PASS badge
NPG_MINT = "#91D1C2"       # Light teal tint
NPG_BG_HI = "#FEF6F5"      # Subtle warm highlight span for Macro column
GRID_COL = "#CBD5E1"
TEXT_MAIN = "#0F172A"
TEXT_MUTED = "#334155"


def style_npg_ax(ax, title: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.32, ls="--", color=GRID_COL, zorder=0)
    ax.set_title(title, loc="left", fontsize=10.6, fontweight="bold", color=TEXT_MAIN, pad=9)


# ---------------------------------------------------------------------------
# Figure 3: Kept intact (User explicitly approved current bubble figure)
# ---------------------------------------------------------------------------
def plot_pareto_mas_per_dataset() -> None:
    """Clean TopoDIM-style pastel bubble chart with ALL 15 multi-agent methods (excl. Vanilla & SC@5)."""
    rc_serif = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    }
    # All 15 multi-agent methods from Table 2 (excluding single-model Vanilla & SC@5):
    # (name, score_em_or_f1, token_M)
    panels = [
        ("HumanEval+", "Strict Plus Pass@1 (%)", [
            ("Star", 83.87, 1.32), ("Chain", 82.26, 0.72),
            ("Complete", 79.03, 0.91), ("LLM-Debate", 84.68, 0.97), ("Random", 81.45, 1.03),
            ("DyLAN", 76.61, 1.25), ("GPTSwarm", 82.26, 1.32), ("AgentPrune", 81.45, 0.89),
            ("AgentDropout", 85.48, 0.78), ("G-Designer", 83.87, 1.33),
            ("ARG (K=3)", 81.45, 0.70), ("ARG (K=2)", 84.68, 0.70),
            ("GTD", 83.06, 0.76), ("TopoDIM", 85.48, 1.15), ("Ours", 87.10, 0.60),
        ]),
        ("MBPP+", "Strict Plus Pass@1 (%)", [
            ("Star", 65.09, 3.16), ("Chain", 64.79, 2.17),
            ("Complete", 72.49, 1.38), ("LLM-Debate", 60.36, 3.76), ("Random", 68.34, 3.56),
            ("DyLAN", 68.93, 2.52), ("GPTSwarm", 64.20, 3.19), ("AgentPrune", 63.91, 3.20),
            ("AgentDropout", 64.20, 2.38), ("G-Designer", 65.98, 3.25),
            ("ARG (K=3)", 70.71, 1.44), ("ARG (K=2)", 71.01, 1.13),
            ("GTD", 69.53, 1.13), ("TopoDIM", 69.53, 2.44), ("Ours", 76.92, 0.67),
        ]),
        ("AQuA-RAT", "Accuracy (%)", [
            ("Star", 77.57, 1.80), ("Chain", 89.25, 3.52),
            ("Complete", 89.25, 6.46), ("LLM-Debate", 89.25, 4.50), ("Random", 88.32, 3.86),
            ("DyLAN", 76.64, 1.91), ("GPTSwarm", 88.79, 6.55), ("AgentPrune", 88.79, 4.60),
            ("AgentDropout", 88.32, 4.28), ("G-Designer", 88.32, 5.35),
            ("ARG (K=3)", 89.25, 2.94), ("ARG (K=2)", 86.92, 1.94),
            ("GTD", 89.25, 3.60), ("TopoDIM", 87.85, 2.37), ("Ours", 90.19, 2.62),
        ]),
        ("MMLU-Pro", "Accuracy (%)", [
            ("Star", 63.12, 1.64), ("Chain", 75.00, 3.30),
            ("Complete", 75.62, 5.87), ("LLM-Debate", 76.25, 4.35), ("Random", 76.25, 3.78),
            ("DyLAN", 65.62, 1.65), ("GPTSwarm", 73.12, 5.79), ("AgentPrune", 74.38, 4.01),
            ("AgentDropout", 76.25, 3.63), ("G-Designer", 75.00, 4.91),
            ("ARG (K=3)", 72.50, 2.72), ("ARG (K=2)", 74.38, 1.98),
            ("GTD", 75.62, 3.33), ("TopoDIM", 76.25, 2.56), ("Ours", 76.88, 1.25),
        ]),
        ("HotpotQA", "Token F1 (%)", [
            ("Star", 75.99, 4.17), ("Chain", 75.25, 3.48),
            ("Complete", 76.48, 4.12), ("LLM-Debate", 76.81, 3.77), ("Random", 76.46, 3.64),
            ("DyLAN", 75.34, 2.93), ("GPTSwarm", 74.13, 4.20), ("AgentPrune", 72.81, 3.99),
            ("AgentDropout", 74.70, 3.27), ("G-Designer", 76.12, 3.97),
            ("ARG (K=3)", 71.47, 3.43), ("ARG (K=2)", 75.19, 2.37),
            ("GTD", 76.20, 3.45), ("TopoDIM", 76.84, 2.48), ("Ours", 78.03, 1.50),
        ]),
        ("5-Domain Avg", "5-Domain Macro F1 (%)", [
            ("Star", 73.13, 2.42), ("Chain", 77.31, 2.64),
            ("Complete", 78.57, 3.75), ("LLM-Debate", 77.47, 3.47), ("Random", 78.16, 3.18),
            ("DyLAN", 72.63, 2.05), ("GPTSwarm", 76.50, 4.21), ("AgentPrune", 76.27, 3.34),
            ("AgentDropout", 77.79, 2.87), ("G-Designer", 77.86, 3.76),
            ("ARG (K=3)", 77.08, 2.25), ("ARG (K=2)", 78.44, 1.62),
            ("GTD", 78.73, 2.45), ("TopoDIM", 79.19, 2.20), ("Ours", 81.82, 1.33),
        ]),
    ]
    palette = {
        "SC@5": "#CBD5E1", "Star": "#D7CCC8", "Chain": "#E0E7FF",
        "Complete": "#B8C7D9", "LLM-Debate": "#8EE2CE", "Random": "#E9D5FF",
        "DyLAN": "#FDE68A", "GPTSwarm": "#DFC0F0", "AgentPrune": "#B3D9FA",
        "AgentDropout": "#C5E8B7", "G-Designer": "#FFCBA4",
        "ARG (K=3)": "#FEF08A", "ARG (K=2)": "#FFEFA0",
        "GTD": "#FFD6E0", "TopoDIM": "#D8F5A2", "Ours": "#FF7B7B",
    }

    def smart_label_offsets(pts, xlim, ylim):
        """Simple deterministic repulsion solver in normalized axes coordinates."""
        import numpy as np
        x0, x1 = xlim
        y0, y1 = ylim
        xs = np.array([(p[1] - x0) / (x1 - x0) for p in pts])
        ys = np.array([(p[2] - y0) / (y1 - y0) for p in pts])
        lx = xs.copy()
        ly = ys.copy()
        names = [p[0] for p in pts]
        # Initial slight upward offset for readability
        for i, nm in enumerate(names):
            if nm == "Ours":
                ly[i] = max(0.08, ys[i] - 0.08)
            else:
                ly[i] = min(0.93, ys[i] + 0.03)
        # Iterative repulsion
        for _ in range(180):
            for i in range(len(pts)):
                fx, fy = 0.0, 0.0
                # Soft spring toward own bubble
                tx, ty = xs[i], ys[i] + (-0.07 if names[i] == "Ours" else 0.035)
                fx += 0.14 * (tx - lx[i])
                fy += 0.14 * (ty - ly[i])
                # Repel other labels (ellipse: wider horizontally than vertically)
                for j in range(len(pts)):
                    if i == j:
                        continue
                    dx = lx[i] - lx[j]
                    dy = ly[i] - ly[j]
                    rx = 0.19 if (names[i] == "Ours" or names[j] == "Ours") else 0.175
                    ry = 0.088
                    dist = (dx / rx) ** 2 + (dy / ry) ** 2
                    if dist < 1.0:
                        d = max(dist, 0.01) ** 0.5
                        push = 0.042 * (1.0 - d)
                        angle = np.arctan2(dy / ry, dx / rx + 1e-6)
                        fx += push * rx * np.cos(angle) * 2.2
                        fy += push * ry * np.sin(angle) * 2.2
                # Slight repulsion from other bubbles' centers (not self)
                lx[i] = float(np.clip(lx[i] + fx, 0.09, 0.91))
                ly[i] = float(np.clip(ly[i] + fy, 0.07, 0.90))
        return [(x0 + lx[i] * (x1 - x0), y0 + ly[i] * (y1 - y0)) for i in range(len(pts))]

    with plt.rc_context(rc_serif):
        fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2))
        for idx, (ax, (badge, xlabel, pts)) in enumerate(zip(axes.flat, panels)):
            accs, toks = [p[1] for p in pts], [p[2] for p in pts]
            t_min, t_max = min(toks), max(toks)
            t_span = max(t_max - t_min, 0.25)
            x_span = max(accs) - min(accs)
            xlim = (min(accs) - 0.16 * x_span, max(accs) + 0.18 * x_span)
            ylim = (max(0.0, t_min - 0.22 * t_span), t_max + 0.22 * t_span)
            for name, acc, tok in sorted(pts, key=lambda x: -x[2]):
                norm = (tok - t_min) / t_span
                sz = 260 + 2500 * (norm ** 1.25)
                is_ours = (name == "Ours")
                is_recent = name in ("GTD", "TopoDIM", "ARG (K=2)", "ARG (K=3)", "Complete")
                ax.scatter(
                    acc, tok, s=sz, c=palette[name],
                    alpha=0.92 if is_ours else (0.72 if is_recent else 0.60),
                    edgecolors="#C53030" if is_ours else ("#475569" if is_recent else "#64748B"),
                    linewidths=2.0 if is_ours else (0.9 if is_recent else 0.45),
                    zorder=6 if is_ours else (4 if is_recent else 3),
                )
            label_pos = smart_label_offsets(pts, xlim, ylim)
            for (name, acc, tok), (lx, ly) in zip(pts, label_pos):
                is_ours = (name == "Ours")
                is_key = name in ("GTD", "TopoDIM", "ARG (K=2)", "Complete")
                txt = "OrthoDAG\n(Ours)" if is_ours else name
                # Only draw subtle leader line if label drifted noticeably
                dist_norm = (((lx - acc) / (xlim[1] - xlim[0])) ** 2 + ((ly - tok) / (ylim[1] - ylim[0])) ** 2) ** 0.5
                arrow_kw = dict(arrowstyle="-", color="#94A3B8", lw=0.6, shrinkA=2, shrinkB=4) if dist_norm > 0.065 and not is_ours else None
                if is_ours and dist_norm > 0.05:
                    arrow_kw = dict(arrowstyle="-", color="#C53030", lw=0.9, shrinkA=2, shrinkB=4)
                import matplotlib.patheffects as pe
                ax.annotate(
                    txt, (acc, tok), xytext=(lx, ly), textcoords="data",
                    ha="center", va="center",
                    fontsize=8.6 if is_ours else (7.4 if is_key else 7.0),
                    fontweight="bold" if is_ours else "normal",
                    color="#9B1C1C" if is_ours else "#111827",
                    arrowprops=arrow_kw,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.88)],
                    zorder=8,
                )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xlabel(xlabel, fontsize=10.5)
            if idx % 3 == 0:
                ax.set_ylabel("Token Consumption (Millions)", fontsize=10.5)
            ax.tick_params(labelsize=9.2)
            ax.grid(alpha=0.22, ls="-", color="#CCCCCC", zorder=0)
            ax.text(
                0.97, 0.96, badge, transform=ax.transAxes, ha="right", va="top",
                fontsize=10.3, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="square,pad=0.22", fc="#FCE4D6", ec="none"), zorder=9,
            )
        plt.tight_layout(w_pad=1.0, h_pad=1.25)
        for name in ("fig_pareto_mas_per_dataset", "fig_pareto_15methods"):
            for ext in ("png", "pdf"):
                fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("[Fig 3] Regenerated 15-method fig_pareto_mas_per_dataset.{png,pdf} (excl. Vanilla & SC@5)")


# ---------------------------------------------------------------------------
# Figure 4: 5-Domain 20/20 Controlled Ablation (Nature / NPG Palette)
# ---------------------------------------------------------------------------
def plot_ablation_5domains() -> None:
    domains = ["HumanEval+\n(Plus)", "MBPP+\n(Plus)", "HotpotQA\n(EM)", "AQuA-RAT\n(Acc)", "MMLU-Pro\n(Acc)", "5-Domain\nMacro EM"]
    full = [87.10, 76.92, 64.38, 90.19, 76.88, 79.09]
    wo_topocov = [86.29, 75.74, 60.62, 86.92, 73.12, 76.54]
    wo_dpo = [82.26, 74.26, 63.12, 87.38, 76.25, 76.65]
    wo_pool = [83.87, 68.64, 63.12, 86.45, 72.50, 74.92]
    wo_mask = [90.32, 75.44, 61.25, 87.38, 72.50, 77.38]

    with plt.rc_context(NPG_RC):
        fig, ax = plt.subplots(figsize=(13.2, 4.9))
        x = np.arange(len(domains))
        w = 0.155

        series = [
            ("OrthoDAG (Full, 1.33M Tok, 0% Dup)", full, NPG_RED, -2.0 * w, True),
            ("w/o TopoCov (1D GRU)", wo_topocov, NPG_NAVY, -1.0 * w, False),
            ("w/o Bal-GraphDPO (SFT Only)", wo_dpo, NPG_SKY, 0.0 * w, False),
            ("w/o LexPref-Pool (3-Template)", wo_pool, NPG_SLATE, 1.0 * w, False),
            ("w/o OrthoMask (1.51M Tok +13.5%, 79.5% Dup)", wo_mask, NPG_TEAL, 2.0 * w, False),
        ]

        for label, vals, col, off, is_full in series:
            bars = ax.bar(x + off, vals, w, color=col, edgecolor="white", linewidth=0.5, label=label, zorder=3)
            for idx_b, (b, v) in enumerate(zip(bars, vals)):
                txt = f"{v:.1f}*" if (label.startswith("w/o OrthoMask") and idx_b == 0) else f"{v:.1f}"
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.55, txt,
                    ha="center", va="bottom",
                    fontsize=7.6 if is_full else 7.0,
                    fontweight="bold" if is_full else "normal",
                    color=NPG_RED_DARK if is_full else TEXT_MUTED,
                )

        ax.axvspan(4.52, 5.48, color=NPG_BG_HI, alpha=0.95, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(domains, fontsize=9.4, color=TEXT_MAIN)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color(NPG_RED_DARK)
        ax.set_ylim(54.0, 99.8)
        ax.set_ylabel("Strict Accuracy / EM (%)", fontsize=10.2, color=TEXT_MAIN)
        style_npg_ax(ax, "5-Domain Full Controlled Ablation (20 / 20 Matrix)")
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.3)
        fig.text(
            0.5, -0.02,
            "*Note: w/o OrthoMask on HumanEval+ inflates to 5.00 nodes (100% duplicate roles) & +15% tokens; drops on 4/5 domains (-1.71% Macro EM, +13.5% avg tokens).",
            ha="center", va="top", fontsize=8.2, style="italic", color="#475569",
        )

        plt.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_ablation_5domains.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 4] Saved Nature/NPG fig_ablation_5domains.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 5: Two-Stage Offline Training Dynamics & Gradient Balance (NPG)
# ---------------------------------------------------------------------------
def plot_training_dynamics() -> None:
    from experiment.run_exp18_domain_pilot import build_domain_args, make_model
    from experiment.run_exp36_code_plus_aligned import CLEAN_CODE_ROLES
    from experiment.run_pilot_dag_dpo_general import get_domain_config
    from experiment.train_dag_dpo import _stack_task_embs, build_preference_pairs, compute_cost_aware_dpo_loss, set_random_seed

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
    for _ in range(25):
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
    for _ in range(15):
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

    with plt.rc_context(NPG_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.38, 1.0]})
        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)

        ep_sft = np.arange(1, 26)
        ep_dpo = np.arange(26, 41)
        l1, = ax1.plot(ep_sft, sft_losses, color=NPG_NAVY, lw=2.3, marker="o", ms=3.5, label="Stage 1: SFT NLL Loss")
        l2, = ax1.plot(ep_dpo, dpo_losses, color=NPG_RED, lw=2.3, marker="s", ms=3.5, label="Stage 2: Bal-GraphDPO Loss")
        l3, = ax1_r.plot(ep_dpo, dpo_margins, color=NPG_TEAL, lw=2.3, ls="--", marker="^", ms=4.2, label="Preference Margin")
        ax1.axvline(25.5, color="#94A3B8", ls=":", lw=1.25)
        ax1.set_ylim(0, max(sft_losses) * 1.18)
        ax1_r.set_ylim(1.0, 3.25)
        ax1.text(12.5, max(sft_losses) * 1.06, "Stage 1: SFT", ha="center", fontsize=9.0, color=NPG_NAVY, fontweight="bold")
        ax1.text(33.0, max(sft_losses) * 1.06, "Stage 2: Bal-GraphDPO", ha="center", fontsize=9.0, color=NPG_RED_DARK, fontweight="bold")
        ax1.set_xlabel("Training Epoch (40 Epochs Total, 15.4s on CPU)", fontsize=9.8, color=TEXT_MAIN)
        ax1.set_ylabel("Training Loss", fontsize=9.8, color=TEXT_MAIN)
        ax1_r.set_ylabel(r"Preference Margin ($\beta \cdot \Delta \log \pi$)", fontsize=9.8, color=NPG_TEAL)
        style_npg_ax(ax1, "(a) Two-Stage Offline Training Dynamics")
        ax1.legend(handles=[l1, l2, l3], loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=8.3)

        # Panel (b): Gradient ratio diagnosis (alpha=0.2 vs alpha=0.5)
        labels = ["Unbalanced Baseline\n($\\alpha = 0.2$)", "OrthoDAG Balanced\n($\\alpha = 0.5$)"]
        grad_ratios = [9.2, 1.1]
        bars = ax2.bar(labels, grad_ratios, width=0.44, color=[NPG_NAVY, NPG_RED], edgecolor="white", linewidth=0.6, zorder=3)
        ax2.axhline(1.0, color=NPG_TEAL, ls="--", lw=1.35, label="Ideal $1.0\\times$ Balance", zorder=2)
        for idx_b, (b, v) in enumerate(zip(bars, grad_ratios)):
            ax2.text(
                b.get_x() + b.get_width() / 2, v + 0.30, f"{v:.1f}×",
                ha="center", va="bottom", fontweight="bold", fontsize=10.5,
                color=NPG_RED_DARK if idx_b == 1 else NPG_NAVY,
            )
        ax2.set_ylim(0, 11.4)
        ax2.set_ylabel("Edge / Node Gradient Norm Ratio on Shared GRU", fontsize=9.6, color=TEXT_MAIN)
        style_npg_ax(ax2, r"(b) Gradient Balance (9.2$\times \rightarrow$ 1.1$\times$)")
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=8.5)

        plt.tight_layout(w_pad=1.7)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_training_dynamics.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 5] Saved Nature/NPG fig_training_dynamics.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 6: Cross-LLM, Cross-Code & Biennial Math OOD Transfer (NPG)
# ---------------------------------------------------------------------------
def plot_transfer_generalization() -> None:
    with plt.rc_context(NPG_RC):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))

        # (a) Cross-LLM (qwen-flash -> qwen-plus)
        x1 = np.arange(2)
        w = 0.32
        fl_vals = [84.68, 87.10]
        pl_vals = [83.87, 90.32]
        ax1.bar(x1 - w / 2, fl_vals, w, color=[NPG_SKY, NPG_SALMON], edgecolor="white", linewidth=0.5, label="qwen-flash (Source)", zorder=3)
        ax1.bar(x1 + w / 2, pl_vals, w, color=[NPG_NAVY, NPG_RED], edgecolor="white", linewidth=0.5, label="qwen-plus (Zero-Shot)", zorder=3)
        ax1.text(0 - w / 2, fl_vals[0] + 0.35, "84.7", ha="center", va="bottom", fontsize=8.3, color=TEXT_MUTED)
        ax1.text(0 + w / 2, pl_vals[0] + 0.35, "83.9\n(-0.8)", ha="center", va="bottom", fontsize=8.1, color=NPG_NAVY)
        ax1.text(1 - w / 2, fl_vals[1] + 0.35, "87.1", ha="center", va="bottom", fontsize=8.3, color=NPG_RED_DARK)
        ax1.text(1 + w / 2, pl_vals[1] + 0.35, "90.3\n(+3.2)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NPG_RED_DARK)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(["ARG-Designer", "OrthoDAG\n(Ours)"], fontsize=9.3)
        ax1.get_xticklabels()[1].set_fontweight("bold")
        ax1.get_xticklabels()[1].set_color(NPG_RED_DARK)
        ax1.set_ylim(78.0, 95.2)
        ax1.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=9.8, color=TEXT_MAIN)
        style_npg_ax(ax1, "(a) Cross-LLM: qwen-plus (+6.45%)")
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=8.1)

        # (b) Cross-Code Zero-Shot (MBPP+ -> HumanEval+)
        labels_b = ["ARG-Designer\n(In-Domain)", "OrthoDAG Zero-Shot\n" + r"(MBPP+ $\rightarrow$ HE+)", "OrthoDAG\n(In-Domain)"]
        vals_b = [84.68, 86.29, 87.10]
        nodes_b = ["3.48 nodes", "2.99 nodes\n(0.48M Tok)", "4.22 nodes\n(0.60M Tok)"]
        cols_b = [NPG_NAVY, NPG_SKY, NPG_RED]
        bars_b = ax2.bar(np.arange(3), vals_b, width=0.48, color=cols_b, edgecolor="white", linewidth=0.5, zorder=3)
        for i, (b, v, nd) in enumerate(zip(bars_b, vals_b, nodes_b)):
            ax2.text(
                b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}%\n{nd}",
                ha="center", va="bottom", fontsize=8.0,
                fontweight="bold" if i >= 1 else "normal",
                color=NPG_RED_DARK if i == 2 else (NPG_NAVY if i == 0 else "#0E7490"),
            )
        ax2.set_xticks(np.arange(3))
        ax2.set_xticklabels(labels_b, fontsize=8.5)
        ax2.set_ylim(78.0, 92.2)
        ax2.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=9.8, color=TEXT_MAIN)
        style_npg_ax(ax2, "(b) Cross-Code Zero-Shot")

        # (c) Biennial Math Competition OOD (AQuA -> AIME 2025 & 2026)
        x3 = np.arange(3)
        off_aime = [26.67, 40.00, 33.33]
        ours_aime = [36.67, 50.00, 43.33]
        ax3.bar(x3 - w / 2, off_aime, w, color=NPG_NAVY, edgecolor="white", linewidth=0.5, label="ARG-Designer (3.05 nodes)", zorder=3)
        ax3.bar(x3 + w / 2, ours_aime, w, color=NPG_RED, edgecolor="white", linewidth=0.5, label="OrthoDAG (2.00 nodes, -34%)", zorder=3)
        for i in range(3):
            ax3.text(x3[i] - w / 2, off_aime[i] + 1.0, f"{off_aime[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, color=NPG_NAVY)
            ax3.text(x3[i] + w / 2, ours_aime[i] + 1.0, f"{ours_aime[i]:.1f}%\n(+10.0)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NPG_RED_DARK)
        ax3.set_xticks(x3)
        ax3.set_xticklabels(["AIME 2025\n(30)", "AIME 2026\n(30)", "Combined\n(60)"], fontsize=8.9)
        ax3.set_ylim(0, 64.0)
        ax3.set_ylabel("Zero-Shot OOD Accuracy (%)", fontsize=9.8, color=TEXT_MAIN)
        style_npg_ax(ax3, r"(c) Math OOD: AQuA $\rightarrow$ AIME")
        ax3.legend(loc="upper left", frameon=False, fontsize=8.2)

        plt.tight_layout(w_pad=1.5)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_transfer_generalization.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 6] Saved Nature/NPG fig_transfer_generalization.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 7: 5-Domain Stealth Attack (NPG Bars) & 8-Method Pareto (Clean Bubbles)
# ---------------------------------------------------------------------------
def plot_robustness_5domains_true() -> None:
    domains = ["HumanEval+\n(124)", "MBPP+\n(338)", "MMLU-Pro\n(160)", "AQuA-RAT\n(214)", "HotpotQA\n(160 EM)", "5-Domain\nAvg (EM)"]
    off_clean = [84.68, 71.01, 74.38, 86.92, 61.25, 75.65]
    off_atk = [83.87, 73.37, 73.75, 86.92, 58.13, 75.21]
    ours_clean = [87.10, 76.92, 76.88, 90.19, 64.38, 79.09]
    ours_atk = [83.87, 74.26, 74.38, 90.19, 60.62, 76.66]

    with plt.rc_context(NPG_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.0), gridspec_kw={"width_ratios": [1.34, 1.0]})

        x = np.arange(len(domains))
        w = 0.19
        ax1.bar(x - 1.5 * w, off_clean, w, color=NPG_SKY, edgecolor="white", linewidth=0.5, label="ARG-Designer Clean (avg 3.34 nodes)", zorder=3)
        ax1.bar(x - 0.5 * w, off_atk, w, color=NPG_NAVY, edgecolor="white", linewidth=0.5, label="ARG-Designer Attack (8.20M Tok, 48.2% dup)", zorder=3)
        ax1.bar(x + 0.5 * w, ours_clean, w, color=NPG_SALMON, edgecolor="white", linewidth=0.5, label="OrthoDAG Clean (avg 3.14 nodes)", zorder=3)
        ax1.bar(x + 1.5 * w, ours_atk, w, color=NPG_RED, edgecolor="white", linewidth=0.5, label="OrthoDAG Attack (7.10M -13.4%, 0% dup)", zorder=3)

        for i in range(len(domains)):
            ax1.text(x[i] - 0.5 * w, off_atk[i] + 0.5, f"{off_atk[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color=NPG_NAVY)
            diff = ours_atk[i] - off_atk[i]
            lbl = f"{ours_atk[i]:.1f}\n({diff:+.1f})" if i == len(domains) - 1 else f"{ours_atk[i]:.1f}"
            ax1.text(
                x[i] + 1.5 * w, ours_atk[i] + 0.5, lbl,
                ha="center", va="bottom",
                fontsize=7.6 if i == len(domains) - 1 else 7.3,
                fontweight="bold", color=NPG_RED_DARK,
            )

        ax1.axvspan(4.52, 5.48, color=NPG_BG_HI, alpha=0.95, zorder=0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(domains, fontsize=8.8, color=TEXT_MAIN)
        ax1.get_xticklabels()[-1].set_fontweight("bold")
        ax1.get_xticklabels()[-1].set_color(NPG_RED_DARK)
        ax1.set_ylim(50.0, 99.0)
        ax1.set_ylabel("Accuracy / EM Under 1 Stealth Agent (%)", fontsize=10.0, color=TEXT_MAIN)
        style_npg_ax(ax1, "(a) 5-Domain Stealth Prompt-Injection Attack (996 Tasks)")
        ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.96, fontsize=7.5)

        # Panel (b): Keep pastel bubble aesthetic user likes, harmonized with NPG Red Ours & clean title
        methods_8 = [
            ("Complete", 68.12, 5.59, "#B8C7D9", (0, -16)),
            ("Tree", 66.88, 4.64, "#A5D8FF", (4, 16)),
            ("Chain", 70.62, 3.22, "#C5E8B7", (-2, -16)),
            ("G-Designer", 71.25, 4.90, "#FFCBA4", (0, 16)),
            ("LLM-Debate", 75.62, 4.33, "#8EE2CE", (-16, 16)),
            ("Random", 76.25, 3.77, "#DFC0F0", (-8, -18)),
            ("ARG-Designer\n(2-Seed)", 74.06, 1.96, "#FFEFA0", (-26, 14)),
            ("OrthoDAG\n(Ours, 3-Seed)", 74.58, 1.16, NPG_RED, (-28, 18)),
        ]
        toks_8 = [m[2] for m in methods_8]
        t_min, t_max = min(toks_8), max(toks_8)
        for name, acc, tok, col, (dx, dy) in sorted(methods_8, key=lambda r: -r[2]):
            is_ours = "Ours" in name
            norm = (tok - t_min) / (t_max - t_min)
            s = 260 + 1850 * (norm ** 1.3)
            ax2.scatter(
                acc, tok, s=s, c=col,
                alpha=0.92 if is_ours else 0.72,
                edgecolors=NPG_RED_DARK if is_ours else "#475569",
                linewidths=1.8 if is_ours else 0.8,
                zorder=6 if is_ours else 3,
            )
            if is_ours:
                ax2.errorbar(acc, tok, xerr=0.29, fmt="none", ecolor=NPG_RED_DARK, elinewidth=1.5, capsize=3, zorder=7)
            if "ARG-Designer" in name:
                ax2.errorbar(acc, tok, xerr=0.31, fmt="none", ecolor="#475569", elinewidth=1.2, capsize=3, zorder=5)
            ax2.annotate(
                name, (acc, tok), xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center",
                fontsize=8.3 if is_ours else 7.9,
                fontweight="bold" if is_ours else "normal",
                color=NPG_RED_DARK if is_ours else "#1E293B",
                zorder=8,
            )

        ax2.plot([74.58, 76.25], [1.16, 3.77], ls="--", lw=1.2, color=NPG_RED_DARK, alpha=0.55, zorder=2)
        ax2.set_xlim(65.3, 78.2)
        ax2.set_ylim(0.3, 6.55)
        ax2.set_xlabel("MMLU-Pro Attack Accuracy at $T=0.2$ (%)", fontsize=10.0, color=TEXT_MAIN)
        ax2.set_ylabel("Attack Token Consumption (Millions)", fontsize=10.0, color=TEXT_MAIN)
        ax2.grid(alpha=0.28, ls="--", color=GRID_COL, zorder=0)
        style_npg_ax(ax2, "(b) MMLU-Pro ($T=0.2$): 8-Method Adversarial Pareto")
        ax2.text(
            0.97, 0.04,
            "OrthoDAG: 1.16M Tok (-41% to -79%)\n74.58% ± 0.29% (50% compromised)",
            transform=ax2.transAxes, ha="right", va="bottom",
            fontsize=7.9, fontweight="bold", color=NPG_RED_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc=NPG_BG_HI, ec=NPG_SALMON, lw=0.8),
        )

        plt.tight_layout(w_pad=1.6)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_robustness_5domains_true.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 7] Saved Nature/NPG fig_robustness_5domains_true.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 8: 3-Seed Stability, Dual-Hyperparam Sensitivity & O(1) Scaling (NPG)
# ---------------------------------------------------------------------------
def plot_stability_sensitivity_scalability() -> None:
    """Top-venue 2x2 figure strictly synced with Table 7 & Table 8."""
    venue_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "savefig.dpi": 300,
    }
    BASE_DARK = "#354F73"
    BASE_MID = "#5B769E"
    BASE_FILL = "#DCE5F2"
    OURS_MAIN = "#D1493E"
    OURS_DARK = "#A83228"
    OURS_FILL = "#F8DFDC"
    INK_DARK = "#0F172A"
    INK_MUTED = "#475569"
    GRID_LIGHT = "#E2E8F0"
    REF_GRAY = "#64748B"

    def _clean_ax(ax, title: str) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=GRID_LIGHT, lw=0.7, zorder=0)
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", color=INK_DARK, pad=9)

    with plt.rc_context(venue_rc):
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.35))
        ax1, ax2, ax3, ax4 = axes.flat

        # (a) 3-Seed Stability on HumanEval+ (Table 7: Strict Plus, ARG-Designer vs. OrthoDAG)
        seeds = ["Seed 42", "Seed 43", "Seed 44", "3-Seed\nMean"]
        arg_plus = [84.68, 86.29, 83.87, 84.95]
        ours_plus = [87.10, 87.10, 87.90, 87.37]
        arg_std, ours_std = 1.01, 0.38
        x1 = np.arange(4)
        w = 0.34

        ax1.bar(
            x1 - w / 2, arg_plus, w,
            color=[BASE_FILL, BASE_FILL, BASE_FILL, BASE_MID],
            edgecolor=BASE_DARK, linewidth=1.1,
            label="ARG-Designer (3-Seed Mean: 84.95%)", zorder=3,
        )
        ax1.bar(
            x1 + w / 2, ours_plus, w,
            color=[OURS_FILL, OURS_FILL, OURS_FILL, OURS_MAIN],
            edgecolor=OURS_DARK, linewidth=1.05,
            label="OrthoDAG (0/372 Dups, Mean: 87.37%)", zorder=3,
        )
        ax1.errorbar(3 - w / 2, arg_plus[3], yerr=arg_std, fmt="none", ecolor=BASE_DARK, elinewidth=1.4, capsize=3.5, zorder=5)
        ax1.errorbar(3 + w / 2, ours_plus[3], yerr=ours_std, fmt="none", ecolor=OURS_DARK, elinewidth=1.4, capsize=3.5, zorder=5)
        ax1.axvline(2.5, color="#CBD5E1", lw=0.9, ls="--", zorder=1)

        for i in range(4):
            a_lbl = f"{arg_plus[i]:.2f}\n±{arg_std:.2f}" if i == 3 else f"{arg_plus[i]:.2f}"
            o_lbl = f"{ours_plus[i]:.2f}\n±{ours_std:.2f}" if i == 3 else f"{ours_plus[i]:.2f}"
            ax1.text(x1[i] - w / 2, arg_plus[i] + (1.25 if i == 3 else 0.30), a_lbl,
                     ha="center", va="bottom", fontsize=7.6,
                     fontweight="bold" if i == 3 else "normal", color=BASE_DARK)
            ax1.text(x1[i] + w / 2, ours_plus[i] + (0.65 if i == 3 else 0.30), o_lbl,
                     ha="center", va="bottom", fontsize=7.6,
                     fontweight="bold", color=OURS_DARK)

        ax1.set_xticks(x1)
        ax1.set_xticklabels(seeds, fontsize=8.8, color=INK_DARK)
        ax1.set_ylim(80.0, 92.2)
        ax1.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=9.3, color=INK_DARK)
        _clean_ax(ax1, "(a) 3-Seed Stability on HumanEval+ (Table 7)")
        ax1.legend(loc="upper left", frameon=False, fontsize=7.7, borderaxespad=0.3)

        # (b) Hyperparameter Sensitivity (lambda_pop)
        lams = ["0.00", "0.05\n(Default)", "0.15"]
        x2 = np.arange(3)
        acc_lam = [87.90, 87.10, 86.29]
        nodes_lam = [4.22, 4.22, 4.22]
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2.set_zorder(ax2_r.get_zorder() + 1)
        ax2.patch.set_visible(False)
        ax2.plot(x2, acc_lam, color=OURS_MAIN, marker="o", ms=7.0, mfc=OURS_MAIN, mec="white", mew=1.0, lw=2.3, label="Strict Plus (%)", zorder=5)
        ax2.axhline(84.95, color=REF_GRAY, ls="--", lw=1.15, label="ARG-Designer 3-Seed (84.95%)", zorder=3)
        ax2_r.bar(x2, nodes_lam, width=0.34, color=BASE_FILL, edgecolor=BASE_DARK, lw=1.0, alpha=0.85, label="Avg Nodes (4.22)", zorder=1)
        for xi, v in zip(x2, acc_lam):
            ax2.text(xi, v + 0.40, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=OURS_DARK, zorder=6)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lams, fontsize=8.8, color=INK_DARK)
        ax2.set_xlabel(r"DPOP Penalty Weight ($\lambda_{\mathrm{pop}}$)", fontsize=9.2, color=INK_DARK)
        ax2.set_ylim(81.5, 91.2)
        ax2_r.set_ylim(0, 11.2)
        ax2.set_ylabel("Strict Plus Pass@1 (%)", fontsize=9.3, color=OURS_DARK)
        ax2_r.set_ylabel("Avg Generated Nodes", fontsize=9.1, color=BASE_DARK)
        _clean_ax(ax2, r"(b) Sensitivity Across 15× $\lambda_{\mathrm{pop}}$")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=False, fontsize=7.8, borderaxespad=0.35)

        # (c) Node-Edge Loss Balance Sensitivity (alpha)
        alphas = ["0.2\n(Edge-heavy)", "0.5\n(Balanced)", "0.8\n(Node-heavy)"]
        x3 = np.arange(3)
        acc_a = [86.29, 87.10, 86.29]
        tok_a = [0.66, 0.60, 0.64]
        nodes_a = [4.56, 4.22, 4.47]
        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        ax3_r.spines["left"].set_visible(False)
        ax3.set_zorder(ax3_r.get_zorder() + 1)
        ax3.patch.set_visible(False)
        ax3_r.bar(
            x3, tok_a, width=0.34,
            color=[BASE_FILL, OURS_FILL, BASE_FILL],
            edgecolor=[BASE_DARK, OURS_DARK, BASE_DARK], lw=1.05, alpha=0.88,
            label="Eval Tokens (M)", zorder=1,
        )
        ax3.plot(x3, acc_a, color=OURS_MAIN, marker="D", ms=6.8, mfc=OURS_MAIN, mec="white", mew=0.9, lw=2.3, label="Strict Plus (%)", zorder=5)
        ax3.axhline(84.95, color=REF_GRAY, ls="--", lw=1.15, label="ARG-Designer 3-Seed (84.95%)", zorder=3)
        for xi, v, nd, tk in zip(x3, acc_a, nodes_a, tok_a):
            ax3.text(
                xi, v + 0.36, f"{v:.2f}%\n({nd:.2f}n / {tk:.2f}M)", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold" if xi == 1 else "normal",
                color=OURS_DARK if xi == 1 else INK_MUTED, zorder=6,
            )
        ax3.set_xticks(x3)
        ax3.set_xticklabels(alphas, fontsize=8.8, color=INK_DARK)
        ax3.set_xlabel(r"Node-Edge Balance Weight ($\alpha$)", fontsize=9.2, color=INK_DARK)
        ax3.set_ylim(82.5, 90.6)
        ax3_r.set_ylim(0, 1.45)
        ax3.set_ylabel("Strict Plus Pass@1 (%)", fontsize=9.3, color=OURS_DARK)
        ax3_r.set_ylabel("Eval Token Consumption (M)", fontsize=9.1, color=BASE_DARK)
        _clean_ax(ax3, r"(c) Inverted-U Peak at $\alpha = 0.5$")
        h3a, l3a = ax3.get_legend_handles_labels()
        h3b, l3b = ax3_r.get_legend_handles_labels()
        ax3.legend(h3a + h3b, l3a + l3b, loc="lower left", frameon=False, fontsize=7.8, borderaxespad=0.35)

        # (d) Role-Pool Scalability (|R| = 5 -> 100)
        roles_n = ["5", "10", "20", "50", "100"]
        x4 = np.arange(5)
        lat_ms = [3.69, 4.59, 4.97, 5.40, 6.35]
        params_m = [2.103, 2.103, 2.103, 2.103, 2.103]
        ax4_r = ax4.twinx()
        ax4_r.spines["top"].set_visible(False)
        ax4_r.spines["left"].set_visible(False)
        ax4.bar(
            x4, lat_ms, width=0.46,
            color=[BASE_FILL, BASE_FILL, BASE_FILL, BASE_FILL, BASE_MID],
            edgecolor=BASE_DARK, lw=1.05, label="CPU Latency (ms)", zorder=2,
        )
        ax4_r.plot(x4, params_m, color=OURS_MAIN, marker="s", ms=6.0, mfc=OURS_MAIN, mec="white", mew=0.9, lw=2.3, ls="-", label=r"Params: $O(1)$ = 2.10M", zorder=5)
        for xi, v in zip(x4, lat_ms):
            ax4.text(xi, v + 0.22, f"{v:.2f}ms", ha="center", va="bottom", fontsize=8.0,
                     fontweight="bold" if xi == 4 else "normal",
                     color=BASE_DARK if xi == 4 else INK_MUTED)
        ax4.set_xticks(x4)
        ax4.set_xticklabels(roles_n, fontsize=8.8, color=INK_DARK)
        ax4.set_xlabel(r"Candidate Role Pool Size $|\mathcal{R}|$", fontsize=9.2, color=INK_DARK)
        ax4.set_ylim(0, 11.4)
        ax4_r.set_ylim(0, 3.0)
        ax4.set_ylabel("Graph Gen Latency on CPU (ms)", fontsize=9.3, color=INK_DARK)
        ax4_r.set_ylabel("Generator Parameters (M)", fontsize=9.1, color=OURS_DARK)
        _clean_ax(ax4, r"(d) $O(1)$ Scaling Up to 100 Roles")
        h4a, l4a = ax4.get_legend_handles_labels()
        h4b, l4b = ax4_r.get_legend_handles_labels()
        ax4.legend(h4a + h4b, l4a + l4b, loc="upper left", frameon=False, fontsize=7.9, borderaxespad=0.35)

        fig.subplots_adjust(left=0.065, right=0.94, top=0.92, bottom=0.09, wspace=0.30, hspace=0.36)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_stability_sensitivity_scalability.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
    print("[Fig 8] Saved Top-Venue fig_stability_sensitivity_scalability.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 9: 5-Domain Role Redundancy Elimination & Adaptive Sizing (NPG)
# ---------------------------------------------------------------------------
def plot_role_specialization() -> None:
    domains_dup = ["HumanEval+\n(124)", "MBPP+\n(338)", "MMLU-Pro\n(160)", "AQuA-RAT\n(214)", "HotpotQA\n(160)", "5-Domain\n(996)"]
    off_dup_pct = [60 / 124 * 100, 244 / 338 * 100, 60 / 160 * 100, 40 / 214 * 100, 76 / 160 * 100, 480 / 996 * 100]
    ours_dup_pct = [0.0] * 6

    d_names = ["HotpotQA", "MMLU-Pro", "MBPP+", "AQuA-RAT", "HumanEval+"]
    ours_nodes = [2.00, 2.01, 3.45, 4.04, 4.22]
    off_nodes = [3.31, 3.19, 3.47, 3.05, 3.48]

    with plt.rc_context(NPG_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

        x = np.arange(len(domains_dup))
        w = 0.36
        b1 = ax1.bar(x - w / 2, off_dup_pct, w, color=NPG_NAVY, edgecolor="white", linewidth=0.5, label="ARG-Designer (480 / 996)", zorder=3)
        b2 = ax1.bar(x + w / 2, ours_dup_pct, w, color=NPG_RED, edgecolor="white", linewidth=0.5, label="OrthoDAG (0 / 996)", zorder=3)
        for bar, v in zip(b1, off_dup_pct):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NPG_NAVY)
        for bar in b2:
            ax1.text(bar.get_x() + bar.get_width() / 2, 1.5, "0.0%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NPG_RED_DARK)
        ax1.axvspan(4.52, 5.48, color=NPG_BG_HI, alpha=0.95, zorder=0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(domains_dup, fontsize=8.8)
        ax1.get_xticklabels()[-1].set_fontweight("bold")
        ax1.get_xticklabels()[-1].set_color(NPG_RED_DARK)
        ax1.set_ylim(0, 86)
        ax1.set_ylabel("Tasks with Duplicate Roles (%)", fontsize=9.8, color=TEXT_MAIN)
        style_npg_ax(ax1, "(a) Role Redundancy Elimination (0 / 996 Tasks)")
        ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

        x2 = np.arange(len(d_names))
        b3 = ax2.bar(x2 - w / 2, off_nodes, w, color=NPG_SKY, edgecolor="white", linewidth=0.5, label="ARG-Designer (Avg 3.30)", zorder=3)
        b4 = ax2.bar(x2 + w / 2, ours_nodes, w, color=NPG_RED, edgecolor="white", linewidth=0.5, label="OrthoDAG (Avg 3.14)", zorder=3)
        for bar, v in zip(b3, off_nodes):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color=NPG_NAVY)
        for bar, v in zip(b4, ours_nodes):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NPG_RED_DARK)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(d_names, fontsize=9.1)
        ax2.set_ylim(0, 5.25)
        ax2.set_ylabel("Average Generated Agents per Query", fontsize=9.8, color=TEXT_MAIN)
        style_npg_ax(ax2, "(b) Difficulty-Adaptive Team Sizing Across 5 Domains")
        ax2.legend(loc="upper left", frameon=False, fontsize=8.5)

        plt.tight_layout(w_pad=1.6)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_role_specialization_heatmap.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 9] Saved Nature/NPG fig_role_specialization_heatmap.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 10: Case Study Topology Comparison on Mbpp/130 (NPG Soft-Tint Cards)
# ---------------------------------------------------------------------------
def plot_case_study_topology() -> None:
    with plt.rc_context(NPG_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

        def draw_dag(ax, title, nodes_pos, labels, edges, fill_cols, edge_cols, badge_text, badge_color):
            ax.set_xlim(-0.25, 3.45)
            ax.set_ylim(-0.42, 2.38)
            ax.axis("off")
            ax.set_title(title, fontsize=10.6, fontweight="bold", pad=10, color=TEXT_MAIN)

            for i, (x, y) in nodes_pos.items():
                box = mpatches.FancyBboxPatch(
                    (x - 0.46, y - 0.19), 0.92, 0.38,
                    boxstyle="round,pad=0.05",
                    fc=fill_cols[i], ec=edge_cols[i], lw=1.35, zorder=4,
                )
                ax.add_patch(box)
                ax.text(x, y, labels[i], ha="center", va="center", fontsize=8.5, fontweight="bold", color=TEXT_MAIN, zorder=5)

            half_w, half_h = 0.52, 0.25
            for u, v in edges:
                x1, y1 = nodes_pos[u]
                x2, y2 = nodes_pos[v]
                dx, dy = x2 - x1, y2 - y1
                if abs(dx) < 1e-6:
                    sx, sy = x1, y1 + (half_h if dy > 0 else -half_h)
                    ex, ey = x2, y2 - (half_h if dy > 0 else -half_h)
                else:
                    sx, sy = x1 + half_w, y1 + dy * 0.12
                    ex, ey = x2 - half_w, y2 - dy * 0.08
                ax.annotate(
                    "", xy=(ex, ey), xytext=(sx, sy), zorder=6,
                    arrowprops=dict(
                        arrowstyle="-|>,head_width=0.26,head_length=0.44",
                        color="#475569", lw=1.55, shrinkA=2, shrinkB=2,
                    ),
                )

            ax.text(
                1.60, -0.24, badge_text, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.35", fc=badge_color, ec="none"),
            )

        # Left: ARG-Designer on Mbpp/130 (5x Bug Fixer -> FAIL)
        pos_off = {0: (0.36, 1.05), 1: (1.60, 1.85), 2: (1.60, 0.38), 3: (2.84, 1.48), 4: (2.84, 0.38)}
        lbl_off = {i: f"N{i}: Bug Fixer" for i in range(5)}
        fc_off = {i: "#FDECE9" for i in range(5)}
        ec_off = {i: NPG_RED for i in range(5)}
        edges_off = [(0, 1), (0, 2), (2, 3), (3, 4)]
        draw_dag(
            ax1,
            "ARG-Designer on Mbpp/130\n(5× Homogeneous Duplicate Roles)",
            pos_off, lbl_off, edges_off, fc_off, ec_off,
            "Result: EvalPlus Strict Plus FAIL  |  Role Redundancy = 4/5",
            NPG_RED,
        )

        # Right: OrthoDAG on Mbpp/130 (4 Orthogonal Unique Roles -> PASS)
        pos_ours = {0: (0.48, 1.05), 1: (2.56, 1.85), 2: (2.56, 1.05), 3: (2.56, 0.25)}
        lbl_ours = {
            0: "N0: Programming\nExpert",
            1: "N1: Bug Fixer",
            2: "N2: Algorithm\nDesigner",
            3: "N3: Project\nManager",
        }
        fc_ours = {0: "#E6ECF5", 1: "#E0F5F1", 2: "#E2F4FA", 3: "#ECEEF7"}
        ec_ours = {0: NPG_NAVY, 1: NPG_TEAL, 2: NPG_SKY, 3: NPG_SLATE}
        edges_ours = [(0, 1), (0, 2), (0, 3)]
        draw_dag(
            ax2,
            "OrthoDAG (Ours) on Mbpp/130\n(4 Orthogonal Unique Roles, 0 Duplicates)",
            pos_ours, lbl_ours, edges_ours, fc_ours, ec_ours,
            "Result: EvalPlus Strict Plus PASS  |  Role Redundancy = 0/4",
            NPG_TEAL,
        )

        plt.tight_layout(w_pad=1.8)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_case_study_topology.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("[Fig 10] Saved Nature/NPG fig_case_study_topology.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 1: Motivation & Empirical Failure Diagnostics (Top-Venue ML Style)
# ---------------------------------------------------------------------------
def plot_motivation_diagnostics() -> None:
    """3-panel publication-grade Motivation figure (NeurIPS/ICLR/ACL aesthetic).
    Clean 2-hue palette (Steel Blue baseline vs. Coral-Crimson OrthoDAG + Neutral Slate),
    zero sticker boxes, crisp typography, honest shared baselines.
    (a) Homogeneous Role Collapse across 5 benchmarks (996 held-out tasks) vs. OrthoDAG 0%
    (b) Negative Backbone Scaling (qwen-flash -> qwen-plus) reversed by OrthoDAG
    (c) Quadratic O(n^2) Edge-Gradient Dominance on shared Node-GRU (real EXP-21 9-batch dots)
    """
    venue_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "savefig.dpi": 300,
    }

    # Restrained 2-hue top-venue palette
    BASE_DARK = "#354F73"      # Deep steel blue (accent baseline / scatter)
    BASE_MID = "#5B769E"       # Muted steel blue (primary baseline)
    BASE_SOFT = "#8FA5C4"      # Soft steel blue
    BASE_PALE = "#C4D1E3"      # Pale steel blue
    OURS_MAIN = "#D1493E"      # Refined coral-crimson (OrthoDAG)
    OURS_DARK = "#A83228"      # Deep crimson for bold labels
    OURS_TINT = "#FBECEB"      # Very subtle rose tint
    INK_DARK = "#0F172A"
    INK_MUTED = "#475569"
    GRID_LIGHT = "#E2E8F0"
    REF_GRAY = "#64748B"

    with plt.rc_context(venue_rc):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(13.4, 3.75),
            gridspec_kw={"width_ratios": [1.22, 1.02, 0.98], "wspace": 0.34},
        )

        # ---- Panel (a): Horizontal Bar Chart with Honest 0% OrthoDAG Row ----
        d_labels = [
            "OrthoDAG\n(All 5, Ours)",
            "AQuA-RAT\n(n=214)",
            "MMLU-Pro\n(n=160)",
            "HotpotQA\n(n=160)",
            "HumanEval+\n(n=124)",
            "MBPP+\n(n=338)",
        ]
        d_rates = [0.0, 40 / 214 * 100, 60 / 160 * 100, 76 / 160 * 100, 60 / 124 * 100, 244 / 338 * 100]
        y_pos = np.array([0.0, 1.15, 2.05, 2.95, 3.85, 4.75])
        bar_cols = [OURS_MAIN, BASE_PALE, BASE_SOFT, BASE_MID, BASE_MID, BASE_DARK]

        # Subtle divider separating Ours (0%) from Baseline domains
        ax1.axhline(0.58, color="#CBD5E1", lw=0.85, ls="-", zorder=1)

        bars = ax1.barh(
            y_pos[1:], d_rates[1:], height=0.56,
            color=bar_cols[1:], edgecolor="none", zorder=3,
        )
        # Explicit 0.0% anchor marker for OrthoDAG
        ax1.plot(0.6, y_pos[0], marker="o", ms=5.5, color=OURS_MAIN, zorder=4)
        ax1.text(
            3.2, y_pos[0], "0.0%  (0 / 996 duplicated)",
            ha="left", va="center", fontsize=8.4, fontweight="bold", color=OURS_DARK, zorder=5,
        )

        # 5-Domain Mean vertical reference line spanning only baseline rows
        ax1.plot([48.2, 48.2], [0.72, 5.22], color=OURS_MAIN, ls="--", lw=1.25, zorder=4)
        ax1.text(
            49.8, 1.18, "Baseline Mean\n48.2% (480/996)",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color=OURS_DARK,
        )

        for idx_b, (b, v) in enumerate(zip(bars, d_rates[1:])):
            # Avoid overlapping the 48.2% dashed line on HotpotQA (47.5%) and HumanEval+ (48.4%)
            pad = 2.4 if abs(v - 48.2) < 1.5 else 1.5
            ax1.text(
                v + pad, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                ha="left", va="center", fontsize=8.3,
                fontweight="bold" if idx_b == 4 else "normal",
                color=INK_DARK if idx_b == 4 else INK_MUTED,
            )

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(d_labels, fontsize=8.4, color=INK_DARK)
        ax1.get_yticklabels()[0].set_color(OURS_DARK)
        ax1.get_yticklabels()[0].set_fontweight("bold")
        ax1.set_xlim(0, 86)
        ax1.set_ylim(-0.55, 5.35)
        ax1.set_xlabel("Tasks with Cloned Roles (%)", fontsize=9.3, color=INK_DARK, labelpad=5)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.grid(axis="x", color=GRID_LIGHT, lw=0.7, ls="-", zorder=0)
        ax1.set_title("(a) Homogeneous Role Collapse", loc="left", fontsize=10.3, fontweight="bold", color=INK_DARK, pad=10)

        # ---- Panel (b): Clean Top-Venue Slope Chart (qwen-flash -> qwen-plus) ----
        xs = np.array([0.0, 1.0])
        off_y = np.array([84.68, 83.87])
        ours_y = np.array([87.10, 90.32])

        # Vertical slope guides (signature clean slope-chart detail)
        for xv in xs:
            ax2.axvline(xv, color="#CBD5E1", lw=0.85, ls="-", zorder=1)

        # Very subtle divergence band
        ax2.fill_between(xs, off_y, ours_y, color=OURS_TINT, alpha=0.85, zorder=1)

        ax2.plot(
            xs, off_y, color=BASE_MID, lw=2.1, ls="--",
            marker="o", ms=7.2, mfc="white", mec=BASE_DARK, mew=1.8,
            label="ARG-Designer (48.4% dup.)", zorder=5,
        )
        ax2.plot(
            xs, ours_y, color=OURS_MAIN, lw=2.5, ls="-",
            marker="o", ms=7.5, mfc=OURS_MAIN, mec="white", mew=1.2,
            label="OrthoDAG (0% dup.)", zorder=6,
        )

        # Crisp endpoint labels
        ax2.text(-0.06, off_y[0], "84.68%", ha="right", va="center", fontsize=8.4, fontweight="bold", color=BASE_DARK)
        ax2.text(1.06, off_y[1], "83.87%\n(−0.81%)", ha="left", va="center", fontsize=8.3, fontweight="bold", color=BASE_DARK)
        ax2.text(-0.06, ours_y[0], "87.10%", ha="right", va="center", fontsize=8.4, fontweight="bold", color=OURS_DARK)
        ax2.text(1.06, ours_y[1], "90.32%\n(+3.22%)", ha="left", va="center", fontsize=8.4, fontweight="bold", color=OURS_DARK)

        # Clean vertical gap indicator on the right
        gap_x = 0.92
        ax2.annotate(
            "", xy=(gap_x, ours_y[1] - 0.18), xytext=(gap_x, off_y[1] + 0.18),
            arrowprops=dict(arrowstyle="<->", color=OURS_DARK, lw=1.25, shrinkA=0, shrinkB=0),
            zorder=7,
        )
        ax2.text(
            gap_x - 0.04, (ours_y[1] + off_y[1]) / 2, "+6.45%",
            ha="right", va="center", fontsize=8.8, fontweight="bold", color=OURS_DARK,
            zorder=8,
        )

        ax2.set_xticks([0.0, 1.0])
        ax2.set_xticklabels(["qwen-flash\n(Source)", "qwen-plus\n(Stronger LLM)"], fontsize=8.6, color=INK_DARK)
        ax2.set_xlim(-0.42, 1.48)
        ax2.set_ylim(81.8, 92.4)
        ax2.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=9.3, color=INK_DARK, labelpad=4)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="y", color=GRID_LIGHT, lw=0.7, ls="-", zorder=0)
        ax2.set_title("(b) Negative Scaling Reversed", loc="left", fontsize=10.3, fontweight="bold", color=INK_DARK, pad=10)
        ax2.legend(
            loc="lower left", frameon=False, fontsize=8.0,
            handlelength=2.2, markerscale=0.78, borderaxespad=0.4, labelspacing=0.38,
        )

        # ---- Panel (c): Translucent Bar + Matched Strip Plot of Edge/Node Grad Ratio ----
        real_a0_dots = np.array([7.316, 7.889, 2.637, 14.104, 15.803, 2.454, 10.191, 15.097, 7.308])
        jitter = np.array([-0.11, 0.10, -0.07, -0.09, 0.07, 0.08, -0.02, -0.03, 0.02])

        x_g = np.array([0.0, 1.0])
        means = [9.20, 1.10]

        # Left: translucent steel-blue bar with crisp border (lets raw dots breathe cleanly)
        ax3.bar(
            x_g[0], means[0], width=0.46,
            color="#DCE5F2", edgecolor=BASE_DARK, linewidth=1.35, zorder=2,
        )
        # Right: refined coral-crimson bar
        ax3.bar(
            x_g[1], means[1], width=0.46,
            color=OURS_MAIN, edgecolor=OURS_DARK, linewidth=1.0, alpha=0.92, zorder=3,
        )

        # Same-family scatter dots (real 9 batch observations)
        ax3.scatter(
            np.zeros_like(real_a0_dots) + jitter, real_a0_dots,
            s=30, c=BASE_DARK, edgecolors="white", linewidths=0.75, alpha=0.88,
            label="Measured batches (n=9)", zorder=5,
        )

        # Ideal 1.0x reference line in restrained slate gray
        ax3.axhline(1.0, color=REF_GRAY, ls="--", lw=1.1, zorder=1)
        ax3.text(0.50, 1.32, "Ideal 1.0×", ha="center", va="bottom", fontsize=7.6, color=REF_GRAY)

        # Direct, minimal annotations
        ax3.text(0.27, 9.20, "Mean\n9.2×", ha="left", va="center", fontsize=8.3, fontweight="bold", color=BASE_DARK)
        ax3.annotate(
            "Peak 15.8×",
            xy=(0.08, 15.803), xytext=(0.38, 13.85),
            ha="left", va="center", fontsize=8.1, fontweight="bold", color=BASE_DARK,
            arrowprops=dict(arrowstyle="->", color=BASE_DARK, lw=0.95, shrinkA=2, shrinkB=3, connectionstyle="arc3,rad=0.14"),
            zorder=7,
        )
        ax3.text(1.0, 1.10 + 0.50, "1.1×", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=OURS_DARK, zorder=6)

        ax3.set_xticks(x_g)
        ax3.set_xticklabels([r"Unbalanced" + "\n" + r"($\alpha=0.2$)", r"OrthoDAG" + "\n" + r"($\alpha=0.5$)"], fontsize=8.6, color=INK_DARK)
        ax3.set_xlim(-0.48, 1.48)
        ax3.set_ylim(0, 17.8)
        ax3.set_ylabel("Edge / Node Grad Norm Ratio", fontsize=9.3, color=INK_DARK, labelpad=4)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.grid(axis="y", color=GRID_LIGHT, lw=0.7, ls="-", zorder=0)
        ax3.set_title(r"(c) $O(n^2)$ Edge-Gradient Flood", loc="left", fontsize=10.3, fontweight="bold", color=INK_DARK, pad=10)
        ax3.legend(loc="upper right", frameon=False, fontsize=7.9, markerscale=0.88, handletextpad=0.35, borderaxespad=0.35)

        fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.17, wspace=0.34)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_motivation_diagnostics.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
    print("[Fig 1] Saved Top-Venue fig_motivation_diagnostics.{png,pdf}")


if __name__ == "__main__":
    # Keep Fig 3 untouched unless explicitly requested; regenerate Fig 1 & Figs 4-10 in Nature/NPG palette
    plot_motivation_diagnostics()
    plot_ablation_5domains()
    plot_training_dynamics()
    plot_transfer_generalization()
    plot_robustness_5domains_true()
    plot_stability_sensitivity_scalability()
    plot_role_specialization()
    plot_case_study_topology()
    print("[EXP-72] FIGS 4-10 UPGRADED TO NATURE/NPG CLASSIC PALETTE (FIG 3 PRESERVED)!")
