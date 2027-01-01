#!/usr/bin/env python3
"""
Generate pure Work 2 (`OrthoDAG`) Iso-Token Scaling & Zero-Shot Unseen Role Hot-Swap Figure.
Unified Nature / NPG Classic style matching Work 1 (`SparoDAG`, `plot_fig_isotoken_orthogonality.py`):
  - Palette: #E64B35 (NPG Coral Red / Ours), #3C5488 (NPG Navy / SC@k),
    #4DBBD5 (NPG Sky), #8491B4 (NPG Slate), #E6F5FA (Soft Sky Fill), #CBD5E1 (Grid)
  - Clean sans-serif typography, hidden top/right spines, subtle dashed y-grid, Type 42 vector PDF.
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
    npg_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "text.color": "#0F172A",
        "axes.labelcolor": "#0F172A",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    NPG_NAVY = "#3C5488"
    NPG_SKY = "#4DBBD5"
    NPG_SLATE = "#8491B4"
    NPG_RED = "#E64B35"
    NPG_RED_DARK = "#B02A1A"
    NPG_FILL = "#E6F5FA"
    GRID_COL = "#CBD5E1"
    TEXT_MAIN = "#0F172A"
    TEXT_MUTED = "#334155"

    def _style_npg(ax, title: str) -> None:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle="--", color=GRID_COL, linewidth=0.8, alpha=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", color=TEXT_MAIN, pad=10)

    with plt.rc_context(npg_rc):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(14.2, 4.1),
            gridspec_kw={"width_ratios": [1.04, 1.04, 1.12], "wspace": 0.28},
        )

        # ---- Panel (a): MMLU-Pro Iso-Token Scaling ----
        sc_tok_m = np.array([0.14, 0.70, 1.40, 2.11])
        sc_acc_m = np.array([66.25, 68.75, 70.62, 71.25])
        sc_lbl_m = ["SC@1", "SC@5", "SC@10", "SC@15"]

        ax1.fill_between(sc_tok_m, 63.5, sc_acc_m, color=NPG_FILL, alpha=0.78, zorder=1)
        ax1.axhline(sc_acc_m[-1], color=NPG_SLATE, ls="--", lw=1.15, zorder=2)
        ax1.plot(
            sc_tok_m, sc_acc_m, color=NPG_NAVY, lw=2.3,
            marker="o", ms=7.2, mfc="white", mec=NPG_NAVY, mew=2.0,
            label=r"Single-model SC@$k$", zorder=4,
        )
        ox_m, oy_m = 1.25, 76.88
        ax1.scatter(
            [ox_m], [oy_m], marker="D", s=105, c=NPG_RED,
            edgecolors=NPG_RED_DARK, linewidths=0.8, label="OrthoDAG (Ours)", zorder=6,
        )
        ax1.plot([ox_m, ox_m], [sc_acc_m[-1], oy_m - 0.35], color=NPG_RED, ls=":", lw=1.6, zorder=5)

        offsets_m = [(0.05, -0.58), (0.0, -0.68), (0.0, -0.68), (-0.04, -0.68)]
        ha_m = ["left", "center", "center", "right"]
        for x, y, lbl, (dx, dy), ha in zip(sc_tok_m, sc_acc_m, sc_lbl_m, offsets_m, ha_m):
            ax1.text(x + dx, y + dy, f"{lbl}\n{y:.2f}%", ha=ha, va="top", fontsize=8.2, color=TEXT_MUTED)

        ax1.text(ox_m, oy_m + 0.65, "OrthoDAG  76.88% (1.25M)", ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=NPG_RED_DARK)
        ax1.text(ox_m + 0.08, (oy_m + sc_acc_m[-1]) / 2, "+5.63% Acc\n−40.8% Tok",
                 ha="left", va="center", fontsize=8.8, fontweight="bold", color=NPG_RED_DARK)

        ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax1.set_yticks([64, 66, 68, 70, 72, 74, 76, 78, 80])
        ax1.set_xlim(-0.05, 2.38)
        ax1.set_ylim(63.5, 80.2)
        ax1.set_xlabel("Eval Tokens (Millions)", fontsize=10.2, labelpad=4)
        ax1.set_ylabel("Accuracy (%)", fontsize=10.2, labelpad=4)
        _style_npg(ax1, "(a) MMLU-Pro Iso-Token Scaling")
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, framealpha=0.95, fontsize=8.4)

        # ---- Panel (b): AQuA-RAT Iso-Token Scaling ----
        sc_tok_a = np.array([0.14, 0.67, 1.34, 2.03, 2.70])
        sc_acc_a = np.array([78.04, 79.44, 81.31, 80.84, 81.78])

        ax2.fill_between(sc_tok_a, 75.0, sc_acc_a, color=NPG_FILL, alpha=0.78, zorder=1)
        ax2.axhline(sc_acc_a[-1], color=NPG_SLATE, ls="--", lw=1.15, zorder=2)
        ax2.plot(
            sc_tok_a, sc_acc_a, color=NPG_NAVY, lw=2.3,
            marker="o", ms=7.2, mfc="white", mec=NPG_NAVY, mew=2.0,
            label=r"Single-model SC@$k$", zorder=4,
        )
        ox_a, oy_a = 2.62, 90.19
        ax2.scatter(
            [ox_a], [oy_a], marker="D", s=105, c=NPG_RED,
            edgecolors=NPG_RED_DARK, linewidths=0.8, label="OrthoDAG (Ours)", zorder=6,
        )
        ax2.plot([ox_a, ox_a], [sc_acc_a[-1], oy_a - 0.35], color=NPG_RED, ls=":", lw=1.6, zorder=5)

        ax2.text(sc_tok_a[0] + 0.05, sc_acc_a[0] - 0.55, "SC@1\n78.04%", ha="left", va="top", fontsize=8.2, color=TEXT_MUTED)
        ax2.text(sc_tok_a[1], sc_acc_a[1] - 0.65, "SC@5\n79.44%", ha="center", va="top", fontsize=8.2, color=TEXT_MUTED)
        ax2.text(sc_tok_a[2], sc_acc_a[2] + 0.60, "SC@10 (81.31%)", ha="center", va="bottom", fontsize=8.2, color=TEXT_MUTED)
        ax2.text(sc_tok_a[3], sc_acc_a[3] - 0.65, "SC@15\n80.84%", ha="center", va="top", fontsize=8.2, color=TEXT_MUTED)
        ax2.text(sc_tok_a[4] + 0.04, sc_acc_a[4] - 0.65, "SC@20\n81.78%", ha="right", va="top", fontsize=8.2, color=TEXT_MUTED)

        ax2.text(ox_a - 0.04, oy_a + 0.55, "OrthoDAG  90.19% (2.62M)", ha="right", va="bottom",
                 fontsize=9.0, fontweight="bold", color=NPG_RED_DARK)
        ax2.text(ox_a - 0.10, (oy_a + sc_acc_a[-1]) / 2, "+8.41% Acc\n−3.0% Tok",
                 ha="right", va="center", fontsize=8.8, fontweight="bold", color=NPG_RED_DARK)

        ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax2.set_yticks([76, 78, 80, 82, 84, 86, 88, 90, 92])
        ax2.set_xlim(-0.08, 2.98)
        ax2.set_ylim(75.0, 93.0)
        ax2.set_xlabel("Eval Tokens (Millions)", fontsize=10.2, labelpad=4)
        ax2.set_ylabel("Accuracy (%)", fontsize=10.2, labelpad=4)
        _style_npg(ax2, "(b) AQuA-RAT Iso-Token Scaling")
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, framealpha=0.95, fontsize=8.4)

        # ---- Panel (c): Zero-Shot Unseen Role Hot-Swap (|R|: 10 -> 15) ----
        metrics_lbl = ["Unseen\nRecruited", "STEM\nHit Rate", "STEM Acc\n(n=52)"]
        v_direct = np.array([1.25, 0.0, 73.08])
        v_cal = np.array([17.50, 40.4, 76.92])
        x_c = np.arange(len(metrics_lbl))
        w = 0.34

        b1 = ax3.bar(
            x_c - w / 2, v_direct, width=w,
            color=NPG_NAVY, edgecolor="white", linewidth=0.6,
            label=r"Frozen direct ($\lambda=0$)", zorder=3,
        )
        b2 = ax3.bar(
            x_c + w / 2, v_cal, width=w,
            color=NPG_RED, edgecolor="white", linewidth=0.6,
            label=r"+ Sem. calibration ($\lambda=25$)", zorder=3,
        )

        lbl_direct = ["1.25%", "0.0%", "73.08%"]
        lbl_cal = ["17.50%", "40.4%", "76.92%"]
        for bar, val, txt in zip(b1, v_direct, lbl_direct):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.5, txt,
                     ha="center", va="bottom", fontsize=8.2, color=NPG_NAVY)
        deltas = ["14×", "6.2× sel.", "+3.84%"]
        for bar, val, txt, d_txt in zip(b2, v_cal, lbl_cal, deltas):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{txt}\n({d_txt})",
                     ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NPG_RED_DARK)

        ax3.text(
            0.03, 0.68, "0 extra params (2.103M)\n0 / 160 duplicates",
            transform=ax3.transAxes, ha="left", va="top",
            fontsize=8.3, color=NPG_NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=GRID_COL, lw=0.7),
        )

        ax3.set_xticks(x_c)
        ax3.set_xticklabels(metrics_lbl, fontsize=9.0, color=TEXT_MAIN)
        ax3.set_yticks([0, 20, 40, 60, 80])
        ax3.set_ylim(0, 96)
        ax3.set_ylabel("Percentage (%)", fontsize=10.2, labelpad=4)
        _style_npg(ax3, r"(c) Zero-Shot Unseen Roles ($|\mathcal{R}|: 10\to 15$)")
        ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, framealpha=0.95, fontsize=8.2)

        fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.17, wspace=0.28)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_isotoken_orthogonality.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
    print("[Fig 8b] Saved unified NPG Classic fig_isotoken_orthogonality.{png,pdf}")


if __name__ == "__main__":
    plot_isotoken_and_unseen_roles()
