#!/usr/bin/env python3
"""
Generate pure Work 2 (`OrthoDAG`) Figure 8b following Zhuang Liu Lab figure-guide:
  - Palette: #1b76d2 (Classic Blue), #dc8969 (Warm Terracotta), #483e8c (Academic Indigo)
  - Pure black closed 4-side axes, crisp Arial typography, light dashed grid, tidy ticks.
  (a) MMLU-Pro Iso-Token Scaling (SC@1-15 vs. OrthoDAG, 1.25M)
  (b) AQuA-RAT Iso-Token Scaling (SC@1-20 vs. OrthoDAG, 2.62M)
  (c) Zero-Shot Unseen Role Hot-Swap (|R|: 10 -> 15 on MMLU-Pro, 0 extra params, 0/160 dup.)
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


def plot_isotoken_and_unseen_roles() -> None:
    zlab_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "savefig.dpi": 300,
    }

    C_BLUE = "#1b76d2"
    C_BLUE_LT = "#b8d4f2"
    C_INDIGO = "#483e8c"
    C_TERRA = "#dc8969"
    C_TERRA_DK = "#b5522c"
    C_BLACK = "#000000"
    C_GRID = "#b8b8b8"

    def _style_zlab(ax, title: str) -> None:
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color(C_BLACK)
            ax.spines[sp].set_linewidth(0.9)
        ax.grid(True, linestyle="--", color=C_GRID, linewidth=0.7, alpha=0.65, zorder=0)
        ax.set_title(title, fontsize=11.0, color=C_BLACK, pad=8)

    with plt.rc_context(zlab_rc):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(13.8, 4.05),
            gridspec_kw={"width_ratios": [1.04, 1.04, 1.12], "wspace": 0.30},
        )

        # ---- Panel (a): MMLU-Pro Iso-Token Scaling ----
        sc_tok_m = np.array([0.14, 0.70, 1.40, 2.11])
        sc_acc_m = np.array([66.25, 68.75, 70.62, 71.25])
        sc_lbl_m = ["SC@1", "SC@5", "SC@10", "SC@15"]

        ax1.axhline(sc_acc_m[-1], color=C_INDIGO, ls="--", lw=1.2, zorder=2)
        ax1.plot(
            sc_tok_m, sc_acc_m, color=C_BLUE, lw=2.5,
            marker="v", ms=7.2, mfc=C_BLUE, mec=C_BLACK, mew=0.5,
            label=r"Single-model SC@$k$", zorder=4,
        )
        ox_m, oy_m = 1.25, 76.88
        ax1.scatter(
            [ox_m], [oy_m], marker="*", s=210, c=C_TERRA,
            edgecolors=C_BLACK, linewidths=0.7, label="OrthoDAG (Ours)", zorder=6,
        )

        offsets_m = [(0.06, -0.55), (0.0, -0.75), (0.0, -0.75), (-0.04, -0.75)]
        ha_m = ["left", "center", "center", "right"]
        for x, y, lbl, (dx, dy), ha in zip(sc_tok_m, sc_acc_m, sc_lbl_m, offsets_m, ha_m):
            ax1.text(x + dx, y + dy, f"{lbl}\n{y:.2f}%", ha=ha, va="top", fontsize=8.0, color=C_BLACK)

        ax1.text(ox_m, oy_m + 0.55, "OrthoDAG  76.88% (1.25M)", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=C_BLACK)
        ax1.annotate(
            "", xy=(ox_m, oy_m - 0.38), xytext=(ox_m, sc_acc_m[-1] + 0.14),
            arrowprops=dict(arrowstyle="<->", color=C_TERRA_DK, lw=1.4, ls="--", shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax1.text(ox_m + 0.08, (oy_m + sc_acc_m[-1]) / 2, "+5.63% Acc\n−40.8% Tok",
                 ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_TERRA_DK)

        ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax1.set_yticks([64, 66, 68, 70, 72, 74, 76, 78])
        ax1.set_xlim(-0.05, 2.35)
        ax1.set_ylim(63.8, 79.6)
        ax1.set_xlabel("Eval Tokens (Millions)", fontsize=10.2, labelpad=4)
        ax1.set_ylabel("MMLU-Pro Accuracy (%)", fontsize=10.2, labelpad=4)
        _style_zlab(ax1, "(a) MMLU-Pro Iso-Token Scaling")
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, fontsize=8.2)

        # ---- Panel (b): AQuA-RAT Iso-Token Scaling ----
        sc_tok_a = np.array([0.14, 0.67, 1.34, 2.03, 2.70])
        sc_acc_a = np.array([78.04, 79.44, 81.31, 80.84, 81.78])

        ax2.axhline(sc_acc_a[-1], color=C_INDIGO, ls="--", lw=1.2, zorder=2)
        ax2.plot(
            sc_tok_a, sc_acc_a, color=C_BLUE, lw=2.5,
            marker="v", ms=7.2, mfc=C_BLUE, mec=C_BLACK, mew=0.5,
            label=r"Single-model SC@$k$", zorder=4,
        )
        ox_a, oy_a = 2.62, 90.19
        ax2.scatter(
            [ox_a], [oy_a], marker="*", s=210, c=C_TERRA,
            edgecolors=C_BLACK, linewidths=0.7, label="OrthoDAG (Ours)", zorder=6,
        )

        ax2.text(sc_tok_a[0] + 0.06, sc_acc_a[0] - 0.55, "SC@1\n78.04%", ha="left", va="top", fontsize=8.0, color=C_BLACK)
        ax2.text(sc_tok_a[1], sc_acc_a[1] - 0.65, "SC@5\n79.44%", ha="center", va="top", fontsize=8.0, color=C_BLACK)
        ax2.text(sc_tok_a[2], sc_acc_a[2] + 0.65, "SC@10 (81.31%)", ha="center", va="bottom", fontsize=8.0, color=C_BLACK)
        ax2.text(sc_tok_a[3], sc_acc_a[3] - 0.65, "SC@15\n80.84%", ha="center", va="top", fontsize=8.0, color=C_BLACK)
        ax2.text(sc_tok_a[4] + 0.04, sc_acc_a[4] - 0.65, "SC@20\n81.78%", ha="right", va="top", fontsize=8.0, color=C_BLACK)

        ax2.text(ox_a - 0.05, oy_a + 0.50, "OrthoDAG  90.19% (2.62M)", ha="right", va="bottom",
                 fontsize=8.8, fontweight="bold", color=C_BLACK)
        ax2.annotate(
            "", xy=(ox_a, oy_a - 0.38), xytext=(ox_a, sc_acc_a[-1] + 0.14),
            arrowprops=dict(arrowstyle="<->", color=C_TERRA_DK, lw=1.4, ls="--", shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax2.text(ox_a - 0.12, (oy_a + sc_acc_a[-1]) / 2, "+8.41% Acc\n−3.0% Tok",
                 ha="right", va="center", fontsize=8.6, fontweight="bold", color=C_TERRA_DK)

        ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax2.set_yticks([76, 78, 80, 82, 84, 86, 88, 90, 92])
        ax2.set_xlim(-0.05, 2.95)
        ax2.set_ylim(75.4, 92.8)
        ax2.set_xlabel("Eval Tokens (Millions)", fontsize=10.2, labelpad=4)
        ax2.set_ylabel("AQuA-RAT Accuracy (%)", fontsize=10.2, labelpad=4)
        _style_zlab(ax2, "(b) AQuA-RAT Iso-Token Scaling")
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, fontsize=8.2)

        # ---- Panel (c): Zero-Shot Unseen Role Hot-Swap (|R|: 10 -> 15) ----
        metrics_lbl = ["Unseen\nRecruited", "STEM\nHit Rate", "STEM Acc\n(n=52)"]
        v_direct = np.array([1.25, 0.0, 73.08])
        v_cal = np.array([17.50, 40.4, 76.92])
        x_c = np.arange(len(metrics_lbl))
        w = 0.34

        b1 = ax3.bar(
            x_c - w / 2, v_direct, width=w,
            color=C_BLUE_LT, edgecolor=C_BLACK, linewidth=0.7,
            label=r"Frozen direct ($\lambda=0$)", zorder=3,
        )
        b2 = ax3.bar(
            x_c + w / 2, v_cal, width=w,
            color=C_TERRA, edgecolor=C_BLACK, linewidth=0.7,
            label=r"+ Sem. calibration ($\lambda=25$)", zorder=3,
        )

        lbl_direct = ["1.25%", "0.0%", "73.08%"]
        lbl_cal = ["17.50%", "40.4%", "76.92%"]
        for bar, val, txt in zip(b1, v_direct, lbl_direct):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.4, txt,
                     ha="center", va="bottom", fontsize=8.0, color=C_BLACK)
        deltas = ["14×", "6.2× sel.", "+3.84%"]
        for bar, val, txt, d_txt in zip(b2, v_cal, lbl_cal, deltas):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{txt}\n({d_txt})",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLACK)

        ax3.text(
            0.03, 0.70, "0 extra params (2.103M)\n0 / 160 duplicates",
            transform=ax3.transAxes, ha="left", va="top",
            fontsize=8.2, color=C_INDIGO,
        )

        ax3.set_xticks(x_c)
        ax3.set_xticklabels(metrics_lbl, fontsize=9.2)
        ax3.set_yticks([0, 20, 40, 60, 80])
        ax3.set_ylim(0, 96)
        ax3.set_ylabel("Percentage (%)", fontsize=10.2, labelpad=4)
        _style_zlab(ax3, r"(c) Zero-Shot Unseen Roles ($|\mathcal{R}|: 10\to 15$)")
        ax3.grid(True, axis="y", linestyle="--", color=C_GRID, linewidth=0.7, alpha=0.65, zorder=0)
        ax3.grid(False, axis="x")
        ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, fontsize=8.1)

        fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.17, wspace=0.30)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_isotoken_orthogonality.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
    print("[Fig 8b] Saved Zhuang-Liu-Lab style fig_isotoken_orthogonality.{png,pdf}")


if __name__ == "__main__":
    plot_isotoken_and_unseen_roles()
