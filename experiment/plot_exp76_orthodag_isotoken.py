#!/usr/bin/env python3
"""
Generate pure Work 2 (`OrthoDAG`) top-venue publication Figure 8b:
  (a) MMLU-Pro Iso-Token Scaling (SC@1-15 vs. OrthoDAG, exact Table 2 / C1 tokens: 1.25M)
  (b) AQuA-RAT Iso-Token Scaling (SC@1-20 vs. OrthoDAG, exact Table 2 / C1 tokens: 2.62M)
  (c) Zero-Shot Unseen Role Hot-Swap (|R|: 10 -> 15 on MMLU-Pro, 0 extra params, 0/160 dup.)

Aesthetic: Restrained 2-hue top-venue ML style matching Figure 1
(Steel Blue baseline vs. Coral-Crimson OrthoDAG + Neutral Slate).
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
    INK_DARK = "#0F172A"
    INK_MUTED = "#475569"
    GRID_LIGHT = "#E2E8F0"
    REF_GRAY = "#64748B"

    with plt.rc_context(venue_rc):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(13.6, 3.85),
            gridspec_kw={"width_ratios": [1.04, 1.04, 1.12], "wspace": 0.30},
        )

        # ---- Panel (a): MMLU-Pro Iso-Token Scaling ----
        sc_tok_m = np.array([0.14, 0.70, 1.40, 2.11])
        sc_acc_m = np.array([66.25, 68.75, 70.62, 71.25])
        sc_lbl_m = ["SC@1", "SC@5", "SC@10", "SC@15"]

        ax1.fill_between(sc_tok_m, 64.0, sc_acc_m, color=BASE_FILL, alpha=0.40, zorder=1)
        ax1.axhline(sc_acc_m[-1], color=REF_GRAY, ls="--", lw=1.0, zorder=2)
        ax1.plot(
            sc_tok_m, sc_acc_m, color=BASE_DARK, lw=2.1,
            marker="o", ms=6.2, mfc="white", mec=BASE_DARK, mew=1.8,
            label=r"Single-model SC@$k$", zorder=4,
        )
        # OrthoDAG exact Table 2 / C1: 76.88%, 1.25M
        ox_m, oy_m = 1.25, 76.88
        ax1.scatter(
            [ox_m], [oy_m], marker="*", s=185, c=OURS_MAIN,
            edgecolors="white", linewidths=0.7, label="OrthoDAG (Ours)", zorder=6,
        )

        # Point labels for SC@k
        offsets_m = [(0.05, -0.55), (0.0, -0.75), (0.0, -0.75), (-0.04, -0.75)]
        ha_m = ["left", "center", "center", "right"]
        for x, y, lbl, (dx, dy), ha in zip(sc_tok_m, sc_acc_m, sc_lbl_m, offsets_m, ha_m):
            ax1.text(x + dx, y + dy, f"{lbl}\n{y:.2f}%", ha=ha, va="top", fontsize=7.4, color=BASE_DARK)

        # OrthoDAG label & vertical gain arrow
        ax1.text(ox_m, oy_m + 0.55, "OrthoDAG  76.88% (1.25M)", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color=OURS_DARK)
        ax1.annotate(
            "", xy=(ox_m, oy_m - 0.35), xytext=(ox_m, sc_acc_m[-1] + 0.12),
            arrowprops=dict(arrowstyle="<->", color=OURS_MAIN, lw=1.25, ls="--", shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax1.text(ox_m + 0.08, (oy_m + sc_acc_m[-1]) / 2, "+5.63% Acc\n−40.8% Tok",
                 ha="left", va="center", fontsize=8.0, fontweight="bold", color=OURS_DARK)

        ax1.set_xlim(-0.05, 2.32)
        ax1.set_ylim(64.0, 79.4)
        ax1.set_xlabel("Eval Tokens (Millions)", fontsize=9.2, color=INK_DARK, labelpad=4)
        ax1.set_ylabel("MMLU-Pro Accuracy (%)", fontsize=9.2, color=INK_DARK, labelpad=4)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.grid(axis="y", color=GRID_LIGHT, lw=0.7, zorder=0)
        ax1.set_title("(a) MMLU-Pro Iso-Token Scaling", loc="left", fontsize=10.2, fontweight="bold", color=INK_DARK, pad=9)
        ax1.legend(loc="lower right", frameon=False, fontsize=7.8, handlelength=1.8, borderaxespad=0.35)

        # ---- Panel (b): AQuA-RAT Iso-Token Scaling ----
        sc_tok_a = np.array([0.14, 0.67, 1.34, 2.03, 2.70])
        sc_acc_a = np.array([78.04, 79.44, 81.31, 80.84, 81.78])
        sc_lbl_a = ["SC@1", "SC@5", "SC@10", "SC@15", "SC@20"]

        ax2.fill_between(sc_tok_a, 75.5, sc_acc_a, color=BASE_FILL, alpha=0.40, zorder=1)
        ax2.axhline(sc_acc_a[-1], color=REF_GRAY, ls="--", lw=1.0, zorder=2)
        ax2.plot(
            sc_tok_a, sc_acc_a, color=BASE_DARK, lw=2.1,
            marker="o", ms=6.2, mfc="white", mec=BASE_DARK, mew=1.8,
            label=r"Single-model SC@$k$", zorder=4,
        )
        # OrthoDAG exact Table 2 / C1: 90.19%, 2.62M
        ox_a, oy_a = 2.62, 90.19
        ax2.scatter(
            [ox_a], [oy_a], marker="*", s=185, c=OURS_MAIN,
            edgecolors="white", linewidths=0.7, label="OrthoDAG (Ours)", zorder=6,
        )

        # Point labels
        ax2.text(sc_tok_a[0] + 0.06, sc_acc_a[0] - 0.55, "SC@1\n78.04%", ha="left", va="top", fontsize=7.4, color=BASE_DARK)
        ax2.text(sc_tok_a[1], sc_acc_a[1] - 0.65, "SC@5\n79.44%", ha="center", va="top", fontsize=7.4, color=BASE_DARK)
        ax2.text(sc_tok_a[2], sc_acc_a[2] + 0.65, "SC@10 (81.31%)", ha="center", va="bottom", fontsize=7.4, color=BASE_DARK)
        ax2.text(sc_tok_a[3], sc_acc_a[3] - 0.65, "SC@15\n80.84%", ha="center", va="top", fontsize=7.4, color=BASE_DARK)
        ax2.text(sc_tok_a[4] + 0.04, sc_acc_a[4] - 0.65, "SC@20\n81.78%", ha="right", va="top", fontsize=7.4, color=BASE_DARK)

        # OrthoDAG label & vertical gain arrow
        ax2.text(ox_a - 0.05, oy_a + 0.50, "OrthoDAG  90.19% (2.62M)", ha="right", va="bottom",
                 fontsize=8.2, fontweight="bold", color=OURS_DARK)
        ax2.annotate(
            "", xy=(ox_a, oy_a - 0.35), xytext=(ox_a, sc_acc_a[-1] + 0.14),
            arrowprops=dict(arrowstyle="<->", color=OURS_MAIN, lw=1.25, ls="--", shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax2.text(ox_a - 0.12, (oy_a + sc_acc_a[-1]) / 2, "+8.41% Acc\n−3.0% Tok",
                 ha="right", va="center", fontsize=8.0, fontweight="bold", color=OURS_DARK)

        ax2.set_xlim(-0.05, 2.95)
        ax2.set_ylim(75.5, 92.6)
        ax2.set_xlabel("Eval Tokens (Millions)", fontsize=9.2, color=INK_DARK, labelpad=4)
        ax2.set_ylabel("AQuA-RAT Accuracy (%)", fontsize=9.2, color=INK_DARK, labelpad=4)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="y", color=GRID_LIGHT, lw=0.7, zorder=0)
        ax2.set_title("(b) AQuA-RAT Iso-Token Scaling", loc="left", fontsize=10.2, fontweight="bold", color=INK_DARK, pad=9)
        ax2.legend(loc="lower right", frameon=False, fontsize=7.8, handlelength=1.8, borderaxespad=0.35)

        # ---- Panel (c): Zero-Shot Unseen Role Hot-Swap (|R|: 10 -> 15) ----
        metrics_lbl = ["Unseen\nRecruited", "STEM\nHit Rate", "STEM Acc\n(n=52)"]
        v_direct = np.array([1.25, 0.0, 73.08])
        v_cal = np.array([17.50, 40.4, 76.92])
        x_c = np.arange(len(metrics_lbl))
        w = 0.34

        b1 = ax3.bar(
            x_c - w / 2, v_direct, width=w,
            color=BASE_FILL, edgecolor=BASE_DARK, linewidth=1.2,
            label=r"Frozen direct ($\lambda=0$)", zorder=3,
        )
        b2 = ax3.bar(
            x_c + w / 2, v_cal, width=w,
            color=OURS_MAIN, edgecolor=OURS_DARK, linewidth=0.95, alpha=0.92,
            label=r"+ Sem. calibration ($\lambda=25$)", zorder=3,
        )

        # Value labels
        lbl_direct = ["1.25%", "0.0%", "73.08%"]
        lbl_cal = ["17.50%", "40.4%", "76.92%"]
        for bar, val, txt in zip(b1, v_direct, lbl_direct):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.4, txt,
                     ha="center", va="bottom", fontsize=7.5, color=BASE_DARK)
        deltas = ["14×", "6.2× sel.", "+3.84%"]
        for bar, val, txt, d_txt in zip(b2, v_cal, lbl_cal, deltas):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{txt}\n({d_txt})",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OURS_DARK)

        ax3.text(
            0.03, 0.72, "0 extra params (2.103M)\n0 / 160 duplicates",
            transform=ax3.transAxes, ha="left", va="top",
            fontsize=7.6, color=INK_MUTED,
        )

        ax3.set_xticks(x_c)
        ax3.set_xticklabels(metrics_lbl, fontsize=8.4, color=INK_DARK)
        ax3.set_ylim(0, 96)
        ax3.set_ylabel("Percentage (%)", fontsize=9.2, color=INK_DARK, labelpad=4)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.grid(axis="y", color=GRID_LIGHT, lw=0.7, zorder=0)
        ax3.set_title(r"(c) Zero-Shot Unseen Roles ($|\mathcal{R}|: 10\to 15$)", loc="left", fontsize=10.2, fontweight="bold", color=INK_DARK, pad=9)
        ax3.legend(loc="upper left", frameon=False, fontsize=7.7, handlelength=1.6, borderaxespad=0.35)

        fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.17, wspace=0.30)
        for ext in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"fig_isotoken_orthogonality.{ext}", bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
    print("[Fig 8b] Saved clean Work-2 Top-Venue fig_isotoken_orthogonality.{png,pdf}")


if __name__ == "__main__":
    plot_isotoken_and_unseen_roles()
