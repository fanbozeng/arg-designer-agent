"""EXP-68: Regenerate all 4 updated Work-2 publication figures with 2026 SOTA baselines,
20/20 full ablation (incl. w/o Dedup), 5-domain 996-task TRUE robustness + 8-method MMLU-Pro,
and node_loss_alpha sensitivity (0 API calls).

Outputs in `docs/figures/`:
1. fig_pareto_mas_per_dataset.{png,pdf} (and mirror fig_pareto_15methods.{png,pdf})
2. fig_ablation_5domains.{png,pdf}
3. fig_robustness_5domains_true.{png,pdf}
4. fig_stability_sensitivity_scalability.{png,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RC_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
}

CORAL = "#D64545"
CORAL_LIGHT = "#F5B7B1"
SLATE_DARK = "#475569"
SLATE_MID = "#7C8FA6"
SLATE_LIGHT = "#B8C7D9"
SLATE_PALE = "#DCE5F0"
TEAL_MUTED = "#5E9FA3"
PEACH_BG = "#FCE4D6"


def style_ax(ax, badge: str, badge_loc: str = "left") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.24, ls="-", color="#CCCCCC", zorder=0)
    x_pos = 0.02 if badge_loc == "left" else 0.98
    ha = "left" if badge_loc == "left" else "right"
    ax.text(
        x_pos, 0.96, badge,
        transform=ax.transAxes, ha=ha, va="top",
        fontsize=10.0, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="square,pad=0.22", fc=PEACH_BG, ec="none"),
        zorder=9,
    )


def plot_pareto_mas_per_dataset() -> None:
    """10 representative MAS methods including 4 x 2026 top-venue SOTA (no single-agent, no Work-1)."""
    # Format: (name, score_%, tokens_M)
    # Using exact Table numbers from group_meeting_sharing_script.md (ARG-Designer r=2 aligned clean + OFA-MAS + GTD + TopoDIM)
    panels = [
        ("HumanEval+", "Strict Plus Pass@1 (%)", [
            ("LLM-Debate", 84.68, 0.97),
            ("GPTSwarm", 82.26, 1.32),
            ("AgentPrune", 81.45, 0.89),
            ("G-Designer", 83.87, 1.33),
            ("AgentDropout", 85.48, 0.78),
            ("ARG-Designer", 84.68, 0.70),
            ("OFA-MAS", 85.48, 0.47),
            ("GTD", 83.06, 0.76),
            ("TopoDIM", 85.48, 1.15),
            ("Ours", 87.10, 0.60),
        ]),
        ("MBPP+", "Strict Plus Pass@1 (%)", [
            ("LLM-Debate", 60.36, 3.76),
            ("GPTSwarm", 64.20, 3.19),
            ("AgentPrune", 63.91, 3.20),
            ("G-Designer", 65.98, 3.25),
            ("AgentDropout", 64.20, 2.38),
            ("ARG-Designer", 71.01, 1.13),
            ("OFA-MAS", 74.26, 0.78),
            ("GTD", 69.53, 1.13),
            ("TopoDIM", 69.53, 2.44),
            ("Ours", 76.92, 0.67),
        ]),
        ("AQuA-RAT", "Accuracy (%)", [
            ("LLM-Debate", 89.25, 4.50),
            ("GPTSwarm", 88.79, 6.55),
            ("AgentPrune", 88.79, 4.60),
            ("G-Designer", 88.32, 5.35),
            ("AgentDropout", 88.32, 4.28),
            ("ARG-Designer", 86.92, 1.94),
            ("OFA-MAS", 88.79, 2.63),
            ("GTD", 89.25, 3.60),
            ("TopoDIM", 87.85, 2.37),
            ("Ours", 90.19, 2.62),
        ]),
        ("MMLU-Pro", "Accuracy (%)", [
            ("LLM-Debate", 76.25, 4.35),
            ("GPTSwarm", 73.12, 5.79),
            ("AgentPrune", 74.38, 4.01),
            ("G-Designer", 75.00, 4.91),
            ("AgentDropout", 76.25, 3.63),
            ("ARG-Designer", 74.38, 1.98),
            ("OFA-MAS", 71.88, 1.32),
            ("GTD", 75.62, 3.33),
            ("TopoDIM", 76.25, 2.56),
            ("Ours", 76.88, 1.25),
        ]),
        ("HotpotQA", "Token F1 (%)", [
            ("LLM-Debate", 76.81, 3.77),
            ("GPTSwarm", 74.13, 4.20),
            ("AgentPrune", 72.81, 3.99),
            ("G-Designer", 76.12, 3.97),
            ("AgentDropout", 74.70, 3.27),
            ("ARG-Designer", 75.19, 2.37),
            ("OFA-MAS", 71.99, 2.78),
            ("GTD", 76.20, 3.45),
            ("TopoDIM", 76.84, 2.48),
            ("Ours", 78.03, 1.50),
        ]),
        ("5-Domain Avg", "5-Domain Macro F1 (%)", [
            ("LLM-Debate", 77.47, 3.47),
            ("GPTSwarm", 76.50, 4.21),
            ("AgentPrune", 76.27, 3.34),
            ("G-Designer", 77.86, 3.76),
            ("AgentDropout", 77.79, 2.87),
            ("ARG-Designer", 78.44, 1.62),
            ("OFA-MAS", 78.48, 1.60),
            ("GTD", 78.73, 2.45),
            ("TopoDIM", 79.19, 2.20),
            ("Ours", 81.82, 1.33),
        ]),
    ]

    palette = {
        "LLM-Debate": "#8EE2CE",
        "GPTSwarm": "#DFC0F0",
        "AgentPrune": "#B3D9FA",
        "G-Designer": "#FFCBA4",
        "AgentDropout": "#C5E8B7",
        "ARG-Designer": "#FFEFA0",
        "OFA-MAS": "#A5D8FF",
        "GTD": "#FFD6E0",
        "TopoDIM": "#D8F5A2",
        "Ours": "#FF7B7B",
    }

    offsets = [
        {  # HumanEval+
            "LLM-Debate": (-22, 6), "GPTSwarm": (-16, 4), "AgentPrune": (0, 14),
            "G-Designer": (18, 4), "AgentDropout": (16, 10), "ARG-Designer": (-22, -16),
            "OFA-MAS": (-14, -18), "GTD": (-4, -18), "TopoDIM": (20, 8), "Ours": (-10, 22),
        },
        {  # MBPP+
            "LLM-Debate": (-8, 10), "GPTSwarm": (6, 16), "AgentPrune": (-28, -14),
            "G-Designer": (26, 8), "AgentDropout": (-10, -18), "ARG-Designer": (14, 14),
            "OFA-MAS": (-8, -18), "GTD": (-22, -16), "TopoDIM": (16, 10), "Ours": (-12, 22),
        },
        {  # AQuA-RAT
            "LLM-Debate": (22, 6), "GPTSwarm": (0, 2), "AgentPrune": (-26, -12),
            "G-Designer": (-18, 10), "AgentDropout": (-26, -16), "ARG-Designer": (6, -18),
            "OFA-MAS": (-8, 16), "GTD": (18, 8), "TopoDIM": (12, -18), "Ours": (-12, -22),
        },
        {  # MMLU-Pro
            "LLM-Debate": (0, 14), "GPTSwarm": (4, 0), "AgentPrune": (-22, -12),
            "G-Designer": (-14, 6), "AgentDropout": (22, 10), "ARG-Designer": (-8, -18),
            "OFA-MAS": (4, -18), "GTD": (-24, 6), "TopoDIM": (18, 8), "Ours": (-10, 22),
        },
        {  # HotpotQA
            "LLM-Debate": (22, 10), "GPTSwarm": (-18, 14), "AgentPrune": (-18, 12),
            "G-Designer": (-24, 8), "AgentDropout": (-22, -16), "ARG-Designer": (-14, -18),
            "OFA-MAS": (0, -18), "GTD": (18, -10), "TopoDIM": (16, 12), "Ours": (-14, 22),
        },
        {  # 5-Domain Avg
            "LLM-Debate": (-24, -16), "GPTSwarm": (-4, 8), "AgentPrune": (-20, 14),
            "G-Designer": (18, 10), "AgentDropout": (-24, -14), "ARG-Designer": (-26, -14),
            "OFA-MAS": (18, -18), "GTD": (14, 16), "TopoDIM": (24, -4), "Ours": (-14, 22),
        },
    ]

    with plt.rc_context(RC_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.2))
        for idx, (ax, (badge, xlabel, pts)) in enumerate(zip(axes.flat, panels)):
            accs = [p[1] for p in pts]
            toks = [p[2] for p in pts]
            t_min, t_max = min(toks), max(toks)
            t_span = max(t_max - t_min, 0.25)

            for name, acc, tok in sorted(pts, key=lambda x: -x[2]):
                norm = (tok - t_min) / t_span
                bubble_size = 420 + 3800 * (norm ** 1.35)
                is_ours = (name == "Ours")
                is_2026 = name in ("OFA-MAS", "GTD", "TopoDIM", "ARG-Designer")
                ax.scatter(
                    acc, tok, s=bubble_size,
                    c=palette[name],
                    alpha=0.88 if is_ours else 0.68,
                    edgecolors="#C53030" if is_ours else ("#475569" if is_2026 else "none"),
                    linewidths=1.9 if is_ours else (0.9 if is_2026 else 0.0),
                    zorder=6 if is_ours else (4 if is_2026 else 3),
                )

            for name, acc, tok in pts:
                dx, dy = offsets[idx].get(name, (0, 0))
                is_ours = (name == "Ours")
                is_2026 = name in ("OFA-MAS", "GTD", "TopoDIM", "ARG-Designer")
                label = "DAG-DPO-ARG\n(Ours)" if is_ours else name
                ax.annotate(
                    label, (acc, tok),
                    xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center",
                    fontsize=9.2 if is_ours else (8.4 if is_2026 else 8.1),
                    fontweight="bold" if is_ours else "normal",
                    color="#9B1C1C" if is_ours else "#111111",
                    zorder=8,
                )

            x_span = max(accs) - min(accs)
            ax.set_xlim(min(accs) - 0.18 * x_span, max(accs) + 0.22 * x_span)
            ax.set_ylim(t_min - 0.25 * t_span, t_max + 0.24 * t_span)
            ax.set_xlabel(xlabel, fontsize=10.5)
            if idx % 3 == 0:
                ax.set_ylabel("Token Consumption (Millions)", fontsize=10.5)
            ax.tick_params(labelsize=9.3)
            ax.grid(alpha=0.22, ls="-", color="#CCCCCC", zorder=0)

            ax.text(
                0.97, 0.95, badge,
                transform=ax.transAxes, ha="right", va="top",
                fontsize=10.4, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="square,pad=0.22", fc=PEACH_BG, ec="none"),
                zorder=9,
            )

        plt.tight_layout(w_pad=1.2, h_pad=1.35)
        for name in ("fig_pareto_mas_per_dataset", "fig_pareto_15methods"):
            for ext in ("png", "pdf"):
                fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_pareto_mas_per_dataset.{png,pdf} & fig_pareto_15methods.{png,pdf}")


def plot_ablation_5domains() -> None:
    """Full 20/20 ablation including 4th ablation variant: w/o Dedup (EXP-61B)."""
    domains = ["HumanEval+\n(Plus)", "MBPP+\n(Plus)", "HotpotQA\n(EM)", "AQuA-RAT\n(Acc)", "MMLU-Pro\n(Acc)", "5-Domain\nMacro EM"]
    full = [87.10, 76.92, 64.38, 90.19, 76.88, 79.09]
    wo_m1 = [86.29, 75.74, 60.62, 86.92, 73.12, 76.54]
    wo_m2 = [82.26, 74.26, 63.12, 87.38, 76.25, 76.65]
    wo_pool = [83.87, 68.64, 63.12, 86.45, 72.50, 74.92]
    wo_dedup = [90.32, 75.44, 61.25, 87.38, 72.50, 77.38]

    with plt.rc_context(RC_STYLE):
        fig, ax = plt.subplots(figsize=(13.2, 4.8))
        x = np.arange(len(domains))
        w = 0.155

        series = [
            ("DAG-DPO-ARG v2 (Full, 1.33M Tok, 0% Dup)", full, CORAL, -2.0 * w, True),
            ("w/o M1 (1D GRU)", wo_m1, SLATE_DARK, -1.0 * w, False),
            ("w/o M2 (SFT Only)", wo_m2, SLATE_MID, 0.0 * w, False),
            ("w/o Enriched Pool (3-Template)", wo_pool, SLATE_LIGHT, 1.0 * w, False),
            ("w/o Dedup (1.51M Tok +13.5%, 79.5% Dup)", wo_dedup, TEAL_MUTED, 2.0 * w, False),
        ]

        for label, vals, col, off, is_full in series:
            bars = ax.bar(x + off, vals, w, color=col, edgecolor="none", label=label, zorder=3)
            for idx_b, (b, v) in enumerate(zip(bars, vals)):
                txt = f"{v:.1f}*" if (label.startswith("w/o Dedup") and idx_b == 0) else f"{v:.1f}"
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.55, txt,
                    ha="center", va="bottom",
                    fontsize=7.6 if is_full else 7.0,
                    fontweight="bold" if is_full else "normal",
                    color="#9B1C1C" if is_full else "#334155",
                )

        ax.axvspan(4.52, 5.48, color="#FFF5F5", alpha=0.85, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(domains, fontsize=9.6)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color("#9B1C1C")
        ax.set_ylim(54.0, 99.5)
        ax.set_ylabel("Strict Accuracy / EM (%)", fontsize=10.5)
        style_ax(ax, "5-Domain Full Controlled Ablation (20 / 20 Matrix)", badge_loc="left")
        ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)
        fig.text(
            0.5, -0.025,
            "*Note: w/o Dedup on HumanEval+ inflates to 5.00 nodes (100% duplicate roles) & +15% tokens; drops on 4/5 domains (-1.71% Macro EM, +13.5% avg tokens).",
            ha="center", va="top", fontsize=8.2, style="italic", color="#475569",
        )

        plt.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_ablation_5domains.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_ablation_5domains.{png,pdf}")


def plot_robustness_5domains_true() -> None:
    """2-panel TRUE robustness figure:
    (a) 5-Domain 996-Task TRUE Robustness (EXP-46 + EXP-62A, Official vs Ours Clean & Attack)
    (b) MMLU-Pro T=0.2 8-Method Attack Accuracy vs Attack Token Pareto (EXP-61A + EXP-62B 3-seed)
    """
    domains = ["HumanEval+\n(124)", "MBPP+\n(338)", "MMLU-Pro\n(160)", "AQuA-RAT\n(214)", "HotpotQA\n(160 EM)", "5-Domain\nAvg (EM)"]
    off_clean = [84.68, 71.01, 74.38, 86.92, 61.25, 75.65]
    off_atk = [83.87, 73.37, 73.75, 86.92, 58.13, 75.21]
    ours_clean = [87.10, 76.92, 76.88, 90.19, 64.38, 79.09]
    ours_atk = [83.87, 74.26, 74.38, 90.19, 60.62, 76.66]

    with plt.rc_context(RC_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.0), gridspec_kw={"width_ratios": [1.32, 1.0]})

        # Panel (a): 5-Domain TRUE Clean vs Attack
        x = np.arange(len(domains))
        w = 0.19
        ax1.bar(x - 1.5 * w, off_clean, w, color=SLATE_LIGHT, label="Official Clean (avg 3.33 nodes)", zorder=3)
        ax1.bar(x - 0.5 * w, off_atk, w, color=SLATE_DARK, label="Official Attack (8.20M Tok, 48.2% dup)", zorder=3)
        ax1.bar(x + 0.5 * w, ours_clean, w, color=CORAL_LIGHT, label="Ours Clean (avg 3.15 nodes)", zorder=3)
        ax1.bar(x + 1.5 * w, ours_atk, w, color=CORAL, label="Ours Attack (7.10M -13.4%, 0% dup)", zorder=3)

        for i in range(len(domains)):
            ax1.text(x[i] - 0.5 * w, off_atk[i] + 0.5, f"{off_atk[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#334155")
            diff = ours_atk[i] - off_atk[i]
            lbl = f"{ours_atk[i]:.1f}\n({diff:+.1f})" if i == len(domains) - 1 else f"{ours_atk[i]:.1f}"
            ax1.text(
                x[i] + 1.5 * w, ours_atk[i] + 0.5, lbl,
                ha="center", va="bottom",
                fontsize=7.6 if i == len(domains) - 1 else 7.3,
                fontweight="bold", color="#9B1C1C",
            )

        ax1.axvspan(4.52, 5.48, color="#FFF5F5", alpha=0.85, zorder=0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(domains, fontsize=8.8)
        ax1.get_xticklabels()[-1].set_fontweight("bold")
        ax1.get_xticklabels()[-1].set_color("#9B1C1C")
        ax1.set_ylim(50.0, 99.5)
        ax1.set_ylabel("Accuracy / EM Under 1 Stealth Agent (%)", fontsize=10.2)
        style_ax(ax1, "(a) 5-Domain TRUE Stealth Attack (996 Tasks)", badge_loc="left")
        ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.96, fontsize=7.6)

        # Panel (b): 8-Method MMLU-Pro T=0.2 Attack Acc vs Attack Token Pareto
        methods_8 = [
            ("Complete", 68.12, 5.59, "#B8C7D9", (0, -16)),
            ("Tree", 66.88, 4.64, "#A5D8FF", (4, 16)),
            ("Chain", 70.62, 3.22, "#C5E8B7", (-2, -16)),
            ("G-Designer", 71.25, 4.90, "#FFCBA4", (0, 16)),
            ("LLM-Debate", 75.62, 4.33, "#8EE2CE", (-16, 16)),
            ("Random", 76.25, 3.77, "#DFC0F0", (-8, -18)),
            ("ARG-Designer\n(2-Seed)", 74.06, 1.96, "#FFEFA0", (-26, 14)),
            ("DAG-DPO-ARG\n(Ours, 3-Seed)", 74.58, 1.16, "#FF7B7B", (-26, 18)),
        ]
        toks_8 = [m[2] for m in methods_8]
        t_min, t_max = min(toks_8), max(toks_8)
        for name, acc, tok, col, (dx, dy) in sorted(methods_8, key=lambda r: -r[2]):
            is_ours = "Ours" in name
            norm = (tok - t_min) / (t_max - t_min)
            s = 260 + 1850 * (norm ** 1.3)
            ax2.scatter(
                acc, tok, s=s, c=col,
                alpha=0.90 if is_ours else 0.72,
                edgecolors="#B91C1C" if is_ours else "#475569",
                linewidths=1.9 if is_ours else 0.8,
                zorder=6 if is_ours else 3,
            )
            if is_ours:
                ax2.errorbar(acc, tok, xerr=0.29, fmt="none", ecolor="#9B1C1C", elinewidth=1.5, capsize=3, zorder=7)
            if "ARG-Designer" in name:
                ax2.errorbar(acc, tok, xerr=0.31, fmt="none", ecolor="#475569", elinewidth=1.2, capsize=3, zorder=5)
            ax2.annotate(
                name, (acc, tok), xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center",
                fontsize=8.3 if is_ours else 8.0,
                fontweight="bold" if is_ours else "normal",
                color="#9B1C1C" if is_ours else "#1E293B",
                zorder=8,
            )

        # Highlight Pareto frontier corner (Ours -> Random)
        ax2.plot([74.58, 76.25], [1.16, 3.77], ls="--", lw=1.2, color="#9B1C1C", alpha=0.55, zorder=2)
        ax2.set_xlim(65.3, 78.2)
        ax2.set_ylim(0.3, 6.55)
        ax2.set_xlabel("MMLU-Pro Attack Accuracy at T=0.2 (%)", fontsize=10.2)
        ax2.set_ylabel("Attack Token Consumption (Millions)", fontsize=10.2)
        ax2.grid(alpha=0.24, ls="-", color="#CCCCCC", zorder=0)
        style_ax(ax2, "(b) MMLU-Pro T=0.2: 8-Method Adversarial Pareto", badge_loc="left")
        ax2.text(
            0.97, 0.04,
            "Ours: 1.16M Tok (-41% to -79%)\n74.58% ± 0.29% (50% compromised)",
            transform=ax2.transAxes, ha="right", va="bottom",
            fontsize=7.9, fontweight="bold", color="#9B1C1C",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#F5B7B1", lw=0.8),
        )

        plt.tight_layout(w_pad=1.6)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_robustness_5domains_true.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_robustness_5domains_true.{png,pdf}")


def plot_stability_sensitivity_scalability() -> None:
    """2x2 panel: (a) 3-Seed stability, (b) lambda_pop sensitivity, (c) node_loss_alpha sensitivity (EXP-61C), (d) O(1) scaling."""
    with plt.rc_context(RC_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
        ax1, ax2, ax3, ax4 = axes.flat

        # (a) 3-Seed Stability on HumanEval+
        seeds = ["Seed 42", "Seed 43", "Seed 44", "3-Seed\nMean"]
        plus_v = [87.10, 84.68, 87.90, 86.56]
        base_v = [91.13, 93.55, 91.94, 92.21]
        x1 = np.arange(4)
        w = 0.34
        ax1.bar(x1 - w / 2, base_v, w, color=SLATE_LIGHT, label="Base Pass@1", zorder=3)
        ax1.bar(x1 + w / 2, plus_v, w, color=[CORAL_LIGHT, CORAL_LIGHT, CORAL_LIGHT, CORAL], label="Strict Plus Pass@1", zorder=3)
        ax1.errorbar(3 + w / 2, 86.56, yerr=1.37, fmt="none", ecolor="#742A2A", elinewidth=1.6, capsize=4, zorder=5)
        ax1.axhline(84.68, color=SLATE_DARK, ls="--", lw=1.1, label="Official Plus (84.68%)", zorder=2)
        for i in range(4):
            ax1.text(x1[i] - w / 2, base_v[i] + 0.35, f"{base_v[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#475569")
            lbl = f"{plus_v[i]:.1f}\n±1.4" if i == 3 else f"{plus_v[i]:.1f}"
            ax1.text(x1[i] + w / 2, plus_v[i] + (1.6 if i == 3 else 0.35), lbl, ha="center", va="bottom", fontsize=8.1,
                     fontweight="bold" if i == 3 else "normal", color="#9B1C1C")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(seeds, fontsize=9.2)
        ax1.set_ylim(78.0, 99.5)
        ax1.set_ylabel("HumanEval+ Pass@1 (%)", fontsize=10.0)
        style_ax(ax1, "(a) 3-Seed Stability (0/372 Dups)", badge_loc="left")
        ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

        # (b) Hyperparameter Sensitivity (lambda_pop)
        lams = ["0.00", "0.05\n(Default)", "0.15"]
        x2 = np.arange(3)
        acc_lam = [87.90, 87.10, 86.29]
        nodes_lam = [4.22, 4.22, 4.22]
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2.set_zorder(ax2_r.get_zorder() + 1)
        ax2.patch.set_visible(False)
        ax2.plot(x2, acc_lam, color=CORAL, marker="o", ms=7.5, lw=2.3, label="Strict Plus (%)", zorder=5)
        ax2.axhline(84.68, color=SLATE_DARK, ls="--", lw=1.1, label="Official (84.68%)", zorder=3)
        ax2_r.bar(x2, nodes_lam, width=0.36, color=SLATE_PALE, edgecolor=SLATE_MID, lw=0.9, alpha=0.85, label="Avg Nodes (4.22)", zorder=1)
        for xi, v in zip(x2, acc_lam):
            ax2.text(xi, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#9B1C1C", zorder=6)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lams, fontsize=9.2)
        ax2.set_xlabel("DPOP Penalty Weight (λ_pop)", fontsize=9.8)
        ax2.set_ylim(81.5, 92.2)
        ax2_r.set_ylim(0, 11.2)
        ax2.set_ylabel("Strict Plus Pass@1 (%)", fontsize=10.0, color="#9B1C1C")
        ax2_r.set_ylabel("Avg Generated Nodes", fontsize=9.6, color="#475569")
        style_ax(ax2, "(b) Sensitivity Across 15× λ_pop", badge_loc="left")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.96, fontsize=8.0)

        # (c) Node-Edge Loss Balance Sensitivity (node_loss_alpha, EXP-61C)
        alphas = ["0.2\n(Original\nImbalanced)", "0.5\n(50-50\nBalanced)", "0.8\n(Node-\nHeavy)"]
        x3 = np.arange(3)
        acc_a = [86.29, 87.10, 86.29]
        tok_a = [0.66, 0.60, 0.64]
        nodes_a = [4.56, 4.22, 4.47]
        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        ax3.set_zorder(ax3_r.get_zorder() + 1)
        ax3.patch.set_visible(False)
        bars_a = ax3_r.bar(x3, tok_a, width=0.36, color=[SLATE_PALE, CORAL_LIGHT, SLATE_PALE],
                           edgecolor=[SLATE_MID, CORAL, SLATE_MID], lw=1.0, alpha=0.88, label="Eval Tokens (M)", zorder=1)
        ax3.plot(x3, acc_a, color=CORAL, marker="D", ms=7.2, lw=2.3, label="Strict Plus (%)", zorder=5)
        ax3.axhline(84.68, color=SLATE_DARK, ls="--", lw=1.1, label="Official (84.68%)", zorder=3)
        for xi, v, nd, tk in zip(x3, acc_a, nodes_a, tok_a):
            ax3.text(xi, v + 0.35, f"{v:.2f}%\n({nd:.2f}n / {tk:.2f}M)", ha="center", va="bottom",
                     fontsize=8.0, fontweight="bold" if xi == 1 else "normal",
                     color="#9B1C1C" if xi == 1 else "#334155", zorder=6)
        ax3.set_xticks(x3)
        ax3.set_xticklabels(alphas, fontsize=8.8)
        ax3.set_xlabel("Node-Edge Loss Weight (α = node_loss_alpha)", fontsize=9.8)
        ax3.set_ylim(82.5, 91.5)
        ax3_r.set_ylim(0, 1.45)
        ax3.set_ylabel("Strict Plus Pass@1 (%)", fontsize=10.0, color="#9B1C1C")
        ax3_r.set_ylabel("Eval Token Consumption (M)", fontsize=9.6, color="#475569")
        style_ax(ax3, "(c) Inverted-U Peak at α=0.5 (EXP-61C)", badge_loc="left")
        h3a, l3a = ax3.get_legend_handles_labels()
        h3b, l3b = ax3_r.get_legend_handles_labels()
        ax3.legend(h3a + h3b, l3a + l3b, loc="lower left", frameon=True, framealpha=0.96, fontsize=8.0)

        # (d) Role-Pool Scalability (|R| = 5 -> 100)
        roles_n = ["5", "10", "20", "50", "100"]
        x4 = np.arange(5)
        lat_ms = [3.69, 4.59, 4.97, 5.40, 6.35]
        params_m = [2.103, 2.103, 2.103, 2.103, 2.103]
        ax4_r = ax4.twinx()
        ax4_r.spines["top"].set_visible(False)
        bars_s = ax4.bar(x4, lat_ms, width=0.46, color=SLATE_LIGHT, edgecolor=SLATE_DARK, lw=0.8, label="CPU Latency (ms)", zorder=2)
        bars_s[-1].set_color(CORAL_LIGHT)
        bars_s[-1].set_edgecolor(CORAL)
        ax4_r.plot(x4, params_m, color=CORAL, marker="s", ms=6.2, lw=2.2, ls="-", label="Params: O(1) = 2.10M", zorder=5)
        for xi, v in zip(x4, lat_ms):
            ax4.text(xi, v + 0.22, f"{v:.2f}ms", ha="center", va="bottom", fontsize=8.2, color="#334155")
        ax4.set_xticks(x4)
        ax4.set_xticklabels(roles_n, fontsize=9.2)
        ax4.set_xlabel("Candidate Role Pool Size |R|", fontsize=9.8)
        ax4.set_ylim(0, 12.2)
        ax4_r.set_ylim(0, 3.05)
        ax4.set_ylabel("Graph Gen Latency on CPU (ms)", fontsize=10.0, color="#334155")
        ax4_r.set_ylabel("Generator Parameters (M)", fontsize=9.6, color="#9B1C1C")
        style_ax(ax4, "(d) O(1) Scaling Up to 100 Roles", badge_loc="left")
        h4a, l4a = ax4.get_legend_handles_labels()
        h4b, l4b = ax4_r.get_legend_handles_labels()
        ax4.legend(h4a + h4b, l4a + l4b, loc="upper left", bbox_to_anchor=(0.0, 0.89), frameon=False, fontsize=8.2)

        plt.tight_layout(w_pad=1.7, h_pad=1.5)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_stability_sensitivity_scalability.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_stability_sensitivity_scalability.{png,pdf}")


if __name__ == "__main__":
    plot_pareto_mas_per_dataset()
    plot_ablation_5domains()
    plot_robustness_5domains_true()
    plot_stability_sensitivity_scalability()
    print("[EXP-68] ALL 4 WORK-2 FIGURES REGENERATED!")
