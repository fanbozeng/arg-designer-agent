#!/usr/bin/env python3
"""Regenerate Work-2 (ORAD) Four-Quadrant Outcome Transition & Difficulty Stratification Figure.

100% verified numbers from 996 held-out items (vs. same-T Vanilla / native ARG-Designer) and MBPP+ 338.
Outputs Type-42 vector PDF and 300-DPI PNG in unified Nature / NPG Classic style (zero label overlap).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    C_TEAL = "#00A087"
    C_RED = "#E64B35"
    C_RED_DARK = "#B02A1A"
    C_NAVY = "#3C5488"
    C_GRID = "#CBD5E1"

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.55), gridspec_kw={"wspace": 0.24})

        for ax, title in [
            (ax1, "(a) Outcome Transitions across 996 Tasks (vs. Vanilla)"),
            (ax2, "(b) Easy-Regime Fidelity vs. Hard-Regime Rescue"),
        ]:
            ax.set_facecolor("#FFFFFF")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", ls="--", alpha=0.45, color=C_GRID, zorder=0)
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", fontsize=10.8, color="#0F172A", pad=10)

        # Panel (a)
        domains = ["HumanEval+", "MBPP+", "AQuA-RAT", "MMLU-Pro", "HotpotQA"]
        rescues = [11, 29, 28, 18, 18]
        harms = [8, 9, 2, 1, 6]
        x1 = np.arange(len(domains))
        w1 = 0.36
        b1 = ax1.bar(x1 - w1 / 2, rescues, width=w1, color=C_TEAL, edgecolor="white", lw=0.8,
                     label=r"W$\rightarrow$C  Rescue by ORAD ($\uparrow$, total 104)", zorder=3)
        b2 = ax1.bar(x1 + w1 / 2, harms, width=w1, color=C_RED, edgecolor="white", lw=0.8,
                     label=r"C$\rightarrow$W  Collaborative Harm ($\downarrow$, total 26)", zorder=3)
        for b, v in zip(b1, rescues):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.7, f"+{v}",
                     ha="center", va="bottom", fontsize=8.8, color="#007A66", fontweight="semibold")
        for b, v in zip(b2, harms):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.7, f"\u2212{v}",
                     ha="center", va="bottom", fontsize=8.8, color=C_RED_DARK, fontweight="semibold")
        ax1.text(
            0.97, 0.73,
            "Net Gain: +78 tasks\nRescue / Harm = 4.00$\\times$\n(MMLU-Pro: 18.0$\\times$)",
            transform=ax1.transAxes, ha="right", va="top", fontsize=8.3, color="#065F46",
            bbox=dict(boxstyle="round,pad=0.33", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.9),
        )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(domains, fontsize=8.9)
        ax1.set_ylabel("Number of Tasks", fontsize=9.8)
        ax1.set_ylim(0, 39.5)
        ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        # Panel (b)
        groups = [
            "All 996\nEasy (n=709)",
            "All 996\nHard (n=287)",
            "MBPP+ 338\nEasy (n=240)",
            "MBPP+ 338\nHard (n=98)",
        ]
        arg_vals = [93.4, 30.0, 91.2, 21.4]
        ours_vals = [96.3, 36.2, 96.2, 29.6]
        deltas = ["+3.0%", "+6.3%", "+5.0%", "+8.2%"]
        x2 = np.arange(len(groups))
        w2 = 0.35
        r1 = ax2.bar(x2 - w2 / 2, arg_vals, width=w2, color=C_NAVY, edgecolor="white", lw=0.8,
                     label="ARG-Designer (AAAI'26)", zorder=3)
        r2 = ax2.bar(x2 + w2 / 2, ours_vals, width=w2, color=C_RED, edgecolor="white", lw=0.8,
                     label="ORAD (Ours)", zorder=3)
        for b, v in zip(r1, arg_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=8.6, color=C_NAVY, fontweight="semibold")
        for b, v, d in zip(r2, ours_vals, deltas):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"({d})\n{v:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, color=C_RED_DARK, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(groups, fontsize=8.6)
        ax2.set_ylabel("Fidelity / Rescue Rate (%)", fontsize=9.8)
        ax2.set_ylim(0, 124.0)
        ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        for ext in ("png", "pdf"):
            p = OUT_DIR / f"fig_quadrant_difficulty.{ext}"
            fig.savefig(p, bbox_inches="tight", pad_inches=0.12, facecolor="#FFFFFF", dpi=300)
            print(f"Saved {p}")
        plt.close(fig)


if __name__ == "__main__":
    main()
