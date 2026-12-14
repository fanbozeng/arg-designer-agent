"""EXP-56: Generate 4 unified minimalist NeurIPS/ACL companion figures for Work-2 core tables (0 API).

Unified aesthetic (matching fig_pareto_mas_per_dataset & Work-1 fig4):
- Times New Roman / DejaVu Serif typography
- Top/right spines removed, crisp light-gray horizontal grids
- Soft peach (#FCE4D6) panel badges
- Restrained cohesive palette: cool slate-blue/gray tones for baselines & ablations,
  vibrant coral-red (#D64545) reserved exclusively for `DAG-DPO-ARG v2 (Ours)`
- Zero ugly arrows, zero rainbow clutter, 300 DPI PNG + vector PDF.

Outputs in `docs/figures/`:
1. fig_ablation_5domains.{png,pdf}
2. fig_robustness_4domains.{png,pdf}
3. fig_transfer_generalization.{png,pdf}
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
        fontsize=10.2, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="square,pad=0.22", fc=PEACH_BG, ec="none"),
        zorder=9,
    )


def plot_ablation_5domains() -> None:
    domains = ["HumanEval+\n(Plus)", "MBPP+\n(Plus)", "HotpotQA\n(EM)", "AQuA-RAT\n(Acc)", "MMLU-Pro\n(Acc)", "5-Domain\nMacro EM"]
    full = [87.10, 76.92, 64.38, 90.19, 76.88, 79.09]
    wo_m1 = [86.29, 75.74, 60.62, 86.92, 73.12, 76.54]
    wo_m2 = [82.26, 74.26, 63.12, 87.38, 76.25, 76.65]
    wo_pool = [83.87, 68.64, 63.12, 86.45, 72.50, 74.92]

    with plt.rc_context(RC_STYLE):
        fig, ax = plt.subplots(figsize=(12.2, 4.5))
        x = np.arange(len(domains))
        w = 0.19

        series = [
            ("DAG-DPO-ARG v2 (Full)", full, CORAL, -1.5 * w, True),
            ("w/o M1 (1D GRU)", wo_m1, SLATE_DARK, -0.5 * w, False),
            ("w/o M2 (SFT Only)", wo_m2, SLATE_MID, 0.5 * w, False),
            ("w/o Enriched Pool (3-Template)", wo_pool, SLATE_LIGHT, 1.5 * w, False),
        ]

        for label, vals, col, off, is_full in series:
            bars = ax.bar(x + off, vals, w, color=col, edgecolor="none", label=label, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.1f}",
                    ha="center", va="bottom",
                    fontsize=7.9 if is_full else 7.3,
                    fontweight="bold" if is_full else "normal",
                    color="#9B1C1C" if is_full else "#334155",
                )

        ax.axvspan(4.52, 5.48, color="#FFF5F5", alpha=0.85, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(domains, fontsize=9.6)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color("#9B1C1C")
        ax.set_ylim(55.0, 96.5)
        ax.set_ylabel("Strict Accuracy / EM (%)", fontsize=10.5)
        style_ax(ax, "5-Domain Controlled Ablation (15 / 15 Strictly Monotonic)", badge_loc="left")
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.8)

        plt.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_ablation_5domains.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_ablation_5domains.{png,pdf}")


def plot_robustness_4domains() -> None:
    domains = ["HumanEval+", "MBPP+", "MMLU-Pro", "AQuA-RAT", "4-Domain Avg"]
    off_clean = [84.68, 71.01, 74.38, 86.92, 79.25]
    off_atk = [82.26, 72.49, 70.00, 85.98, 77.68]
    ours_clean = [87.10, 76.92, 76.88, 90.19, 82.77]
    ours_atk = [85.48, 75.74, 75.62, 88.32, 81.29]

    with plt.rc_context(RC_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))
        x = np.arange(len(domains))

        # Panel (a): Attack-State Accuracy (Official vs Ours)
        w = 0.34
        b1 = ax1.bar(x - w / 2, off_atk, w, color=SLATE_MID, edgecolor="none", label="Official ARG-Designer (Attack)", zorder=3)
        b2 = ax1.bar(x + w / 2, ours_atk, w, color=CORAL, edgecolor="none", label="DAG-DPO-ARG v2 (Attack, 0 Dups)", zorder=3)
        for i in range(len(domains)):
            ax1.text(x[i] - w / 2, off_atk[i] + 0.5, f"{off_atk[i]:.1f}", ha="center", va="bottom", fontsize=8.1, color="#334155")
            diff = ours_atk[i] - off_atk[i]
            ax1.text(x[i] + w / 2, ours_atk[i] + 0.5, f"{ours_atk[i]:.1f}\n(+{diff:.1f})",
                     ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#9B1C1C")
        ax1.axvspan(3.55, 4.45, color="#FFF5F5", alpha=0.8, zorder=0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(domains, fontsize=9.2, rotation=10, ha="right")
        ax1.get_xticklabels()[-1].set_fontweight("bold")
        ax1.get_xticklabels()[-1].set_color("#9B1C1C")
        ax1.set_ylim(64.0, 96.5)
        ax1.set_ylabel("Accuracy Under 1 Stealth Agent (%)", fontsize=10.2)
        style_ax(ax1, "(a) Attack Accuracy Across 4 Domains (836 Tasks)", badge_loc="left")
        ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

        # Panel (b): Clean vs Attack Paired Bars (Official vs Ours on 4-Domain Avg + 4 domains)
        w2 = 0.19
        ax2.bar(x - 1.5 * w2, off_clean, w2, color=SLATE_LIGHT, label="Official Clean", zorder=3)
        ax2.bar(x - 0.5 * w2, off_atk, w2, color=SLATE_DARK, label="Official Attack", zorder=3)
        ax2.bar(x + 0.5 * w2, ours_clean, w2, color=CORAL_LIGHT, label="Ours Clean", zorder=3)
        ax2.bar(x + 1.5 * w2, ours_atk, w2, color=CORAL, label="Ours Attack", zorder=3)
        for i in range(len(domains)):
            d_off = off_atk[i] - off_clean[i]
            d_ours = ours_atk[i] - ours_clean[i]
            ax2.text(x[i] - w2, max(off_clean[i], off_atk[i]) + 0.5, f"{d_off:+.1f}%", ha="center", va="bottom", fontsize=7.4, color="#475569")
            ax2.text(x[i] + w2, max(ours_clean[i], ours_atk[i]) + 0.5, f"{d_ours:+.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9B1C1C")
        ax2.axvspan(3.55, 4.45, color="#FFF5F5", alpha=0.8, zorder=0)
        ax2.set_xticks(x)
        ax2.set_xticklabels(domains, fontsize=9.2, rotation=10, ha="right")
        ax2.get_xticklabels()[-1].set_fontweight("bold")
        ax2.get_xticklabels()[-1].set_color("#9B1C1C")
        ax2.set_ylim(64.0, 96.5)
        ax2.set_ylabel("Clean vs. Attack Accuracy (%)", fontsize=10.2)
        style_ax(ax2, "(b) Clean-to-Attack Retention (Δ)", badge_loc="left")
        ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)

        plt.tight_layout(w_pad=1.6)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_robustness_4domains.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_robustness_4domains.{png,pdf}")


def plot_transfer_generalization() -> None:
    with plt.rc_context(RC_STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3))

        # (a) Cross-LLM (qwen-flash -> qwen-plus on HumanEval+ Strict Plus)
        x1 = np.arange(2)
        w = 0.32
        fl_vals = [84.68, 87.10]
        pl_vals = [83.87, 90.32]
        ax1.bar(x1 - w / 2, fl_vals, w, color=[SLATE_LIGHT, CORAL_LIGHT], label="qwen-flash (Source)", zorder=3)
        ax1.bar(x1 + w / 2, pl_vals, w, color=[SLATE_DARK, CORAL], label="qwen-plus (Zero-Shot)", zorder=3)
        ax1.text(0 - w / 2, fl_vals[0] + 0.4, "84.7", ha="center", va="bottom", fontsize=8.4, color="#475569")
        ax1.text(0 + w / 2, pl_vals[0] + 0.4, "83.9\n(-0.8)", ha="center", va="bottom", fontsize=8.2, color="#475569")
        ax1.text(1 - w / 2, fl_vals[1] + 0.4, "87.1", ha="center", va="bottom", fontsize=8.4, color="#9B1C1C")
        ax1.text(1 + w / 2, pl_vals[1] + 0.4, "90.3\n(+3.2)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#9B1C1C")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(["Official\nARG-Designer", "DAG-DPO-ARG\n(Ours)"], fontsize=9.2)
        ax1.get_xticklabels()[1].set_fontweight("bold")
        ax1.get_xticklabels()[1].set_color("#9B1C1C")
        ax1.set_ylim(78.0, 95.5)
        ax1.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=10.0)
        style_ax(ax1, "(a) Cross-LLM: qwen-plus (+6.45%)", badge_loc="left")
        ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)

        # (b) Cross-Code Zero-Shot (MBPP+ -> HumanEval+)
        labels_b = ["Official\n(In-Domain)", "Ours Zero-Shot\n(MBPP+→HE+)", "Ours\n(In-Domain)"]
        vals_b = [84.68, 86.29, 87.10]
        nodes_b = ["3.48 nodes", "2.99 nodes\n(0.48M Tok)", "4.22 nodes\n(0.60M Tok)"]
        cols_b = [SLATE_MID, CORAL_LIGHT, CORAL]
        bars_b = ax2.bar(np.arange(3), vals_b, width=0.50, color=cols_b, edgecolor="none", zorder=3)
        bars_b[1].set_edgecolor(CORAL)
        bars_b[1].set_linewidth(1.5)
        for i, (b, v, nd) in enumerate(zip(bars_b, vals_b, nodes_b)):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}%\n{nd}",
                     ha="center", va="bottom", fontsize=8.1,
                     fontweight="bold" if i >= 1 else "normal",
                     color="#9B1C1C" if i >= 1 else "#334155")
        ax2.set_xticks(np.arange(3))
        ax2.set_xticklabels(labels_b, fontsize=8.8)
        ax2.set_ylim(78.0, 92.5)
        ax2.set_ylabel("HumanEval+ Strict Plus (%)", fontsize=10.0)
        style_ax(ax2, "(b) Cross-Code Zero-Shot", badge_loc="left")

        # (c) Biennial Math Competition OOD (AQuA -> AIME 2025 & 2026)
        x3 = np.arange(3)
        off_aime = [26.67, 40.00, 33.33]
        ours_aime = [36.67, 50.00, 43.33]
        ax3.bar(x3 - w / 2, off_aime, w, color=SLATE_MID, label="Official (3.05 nodes)", zorder=3)
        ax3.bar(x3 + w / 2, ours_aime, w, color=CORAL, label="Ours (2.00 nodes, -34%)", zorder=3)
        for i in range(3):
            ax3.text(x3[i] - w / 2, off_aime[i] + 1.0, f"{off_aime[i]:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#334155")
            ax3.text(x3[i] + w / 2, ours_aime[i] + 1.0, f"{ours_aime[i]:.1f}%\n(+10.0)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#9B1C1C")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(["AIME 2025\n(30)", "AIME 2026\n(30)", "Combined\n(60)"], fontsize=9.0)
        ax3.set_ylim(0, 65.0)
        ax3.set_ylabel("Zero-Shot OOD Accuracy (%)", fontsize=10.0)
        style_ax(ax3, "(c) Math OOD: AQuA → AIME", badge_loc="left")
        ax3.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85), frameon=False, fontsize=8.2)

        plt.tight_layout(w_pad=1.5)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_transfer_generalization.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_transfer_generalization.{png,pdf}")


def plot_stability_sensitivity_scalability() -> None:
    with plt.rc_context(RC_STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3))

        # (a) 3-Seed Stability on HumanEval+ (Base & Strict Plus)
        seeds = ["Seed 42", "Seed 43", "Seed 44", "3-Seed\nMean"]
        plus_v = [87.10, 84.68, 87.90, 86.56]
        base_v = [91.13, 93.55, 91.94, 92.21]
        x1 = np.arange(4)
        w = 0.34
        ax1.bar(x1 - w / 2, base_v, w, color=SLATE_LIGHT, label="Base Pass@1", zorder=3)
        bars_p = ax1.bar(x1 + w / 2, plus_v, w, color=[CORAL_LIGHT, CORAL_LIGHT, CORAL_LIGHT, CORAL], label="Strict Plus Pass@1", zorder=3)
        ax1.errorbar(3 + w / 2, 86.56, yerr=1.37, fmt="none", ecolor="#742A2A", elinewidth=1.6, capsize=4, zorder=5)
        ax1.axhline(84.68, color=SLATE_DARK, ls="--", lw=1.1, label="Official Plus (84.68%)", zorder=2)
        for i in range(4):
            ax1.text(x1[i] - w / 2, base_v[i] + 0.35, f"{base_v[i]:.1f}", ha="center", va="bottom", fontsize=7.8, color="#475569")
            lbl = f"{plus_v[i]:.1f}\n±1.4" if i == 3 else f"{plus_v[i]:.1f}"
            ax1.text(x1[i] + w / 2, plus_v[i] + (1.7 if i == 3 else 0.35), lbl, ha="center", va="bottom", fontsize=7.9,
                     fontweight="bold" if i == 3 else "normal", color="#9B1C1C")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(seeds, fontsize=9.0)
        ax1.set_ylim(78.0, 99.0)
        ax1.set_ylabel("HumanEval+ Pass@1 (%)", fontsize=10.0)
        style_ax(ax1, "(a) 3-Seed Stability (0/372 Dups)", badge_loc="left")
        ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.9)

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
        ax2_r.bar(x2, nodes_lam, width=0.38, color=SLATE_PALE, edgecolor=SLATE_MID, lw=0.9, alpha=0.85, label="Avg Nodes (4.22)", zorder=1)
        for xi, v in zip(x2, acc_lam):
            ax2.text(xi, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9B1C1C", zorder=6)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lams, fontsize=9.2)
        ax2.set_xlabel("DPOP Penalty Weight (λ_pop)", fontsize=9.6)
        ax2.set_ylim(81.5, 92.2)
        ax2_r.set_ylim(0, 11.2)
        ax2.set_ylabel("Strict Plus Pass@1 (%)", fontsize=10.0, color="#9B1C1C")
        ax2_r.set_ylabel("Avg Generated Nodes", fontsize=9.6, color="#475569")
        style_ax(ax2, "(b) Sensitivity Across 15× λ_pop", badge_loc="left")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.96, fontsize=7.8)

        # (c) Role-Pool Scalability (|R| = 5 -> 100)
        roles_n = ["5", "10", "20", "50", "100"]
        x3 = np.arange(5)
        lat_ms = [3.69, 4.59, 4.97, 5.40, 6.35]
        params_m = [2.103, 2.103, 2.103, 2.103, 2.103]
        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        bars_s = ax3.bar(x3, lat_ms, width=0.46, color=SLATE_LIGHT, edgecolor=SLATE_DARK, lw=0.8, label="CPU Latency (ms)", zorder=2)
        bars_s[-1].set_color(CORAL_LIGHT)
        bars_s[-1].set_edgecolor(CORAL)
        ax3_r.plot(x3, params_m, color=CORAL, marker="s", ms=6.2, lw=2.2, ls="-", label="Params: O(1) = 2.10M", zorder=5)
        for xi, v in zip(x3, lat_ms):
            ax3.text(xi, v + 0.22, f"{v:.2f}ms", ha="center", va="bottom", fontsize=8.0, color="#334155")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(roles_n, fontsize=9.2)
        ax3.set_xlabel("Candidate Role Pool Size |R|", fontsize=9.6)
        ax3.set_ylim(0, 12.2)
        ax3_r.set_ylim(0, 3.05)
        ax3.set_ylabel("Graph Gen Latency on CPU (ms)", fontsize=9.8, color="#334155")
        ax3_r.set_ylabel("Generator Parameters (M)", fontsize=9.6, color="#9B1C1C")
        style_ax(ax3, "(c) O(1) Scaling Up to 100 Roles", badge_loc="left")
        h3, l3 = ax3.get_legend_handles_labels()
        h4, l4 = ax3_r.get_legend_handles_labels()
        ax3.legend(h3 + h4, l3 + l4, loc="upper left", bbox_to_anchor=(0.0, 0.89), frameon=False, fontsize=8.0)

        plt.tight_layout(w_pad=1.6)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_stability_sensitivity_scalability.{ext}", bbox_inches="tight")
        plt.close(fig)
    print("Saved fig_stability_sensitivity_scalability.{png,pdf}")


if __name__ == "__main__":
    plot_ablation_5domains()
    plot_robustness_4domains()
    plot_transfer_generalization()
    plot_stability_sensitivity_scalability()
    print("[EXP-56] ALL 4 COMPANION FIGURES COMPLETE!")
