"""
Generate Appendix Figure: Circular Tiling Probe (Tiled vs. --no_repeat_fov Untiled in Stage I T4).
Outputs fig_app3_tiling_probe.png (300 DPI) and fig_app3_tiling_probe.pdf.
All numbers match verified Stage I LLRD T4 vs. T4 --no_repeat_fov logs and paired seed=42 McNemar outputs.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


TEAL = "#00897B"
TEAL_LIGHT = "#E0F2F1"
ORANGE = "#E65100"
ORANGE_LIGHT = "#FBE9E7"
NAVY = "#1B2A4A"
SLATE = "#607D8B"
GRAY_BORDER = "#B0BEC5"
BG_LIGHT = "#F7F9FA"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CFD8DC",
        "axes.linewidth": 1.0,
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CFD8DC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def draw_panel_geometry(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title("(a) Input Geometry & Token Grid (Stage I $\\mathcal{T}_4$, 70°)",
                 color=NAVY, pad=7, loc="left", fontsize=10.5)

    # Top context banner: Prior curriculum grid
    banner = mpatches.FancyBboxPatch(
        (2, 85.0), 96, 12.0,
        boxstyle="round,pad=0.5,rounding_size=2",
        facecolor=BG_LIGHT, edgecolor=GRAY_BORDER, linewidth=1.0
    )
    ax.add_patch(banner)
    ax.text(50, 93.0,
            "Prior Stages ($\\mathcal{T}_1$–$\\mathcal{T}_3$) & Teacher: 140×756 px → 10×54 = 540 tokens",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
    ax.text(50, 87.8,
            "LLRD ($\\gamma=0.7$) anchors lower blocks to 10×54 (Block 0 drift = 2.03%)",
            ha="center", va="center", fontsize=7.7, color="#455A64")

    # ---- Row 1: Tiled Baseline ----
    ax.text(2, 77.5, "Baseline Tiled $\\mathcal{T}_4$ (70°)", fontsize=9.3, fontweight="bold", color=TEAL, ha="left")
    ax.text(98, 77.5, "140×756 px | 10×54 = 540 tok", fontsize=8.1, color="#37474F", ha="right")

    bar_x0, bar_y, bar_w, bar_h = 2, 58.0, 96, 15.0
    widths_px = [147, 147, 147, 147, 147, 21]
    curr_x = bar_x0
    for i, wpx in enumerate(widths_px):
        w = bar_w * (wpx / 756.0)
        fc = TEAL_LIGHT if i == 0 else "#B2DFDB"
        rect = mpatches.Rectangle((curr_x, bar_y), w, bar_h,
                                  facecolor=fc, edgecolor=TEAL, linewidth=1.1)
        ax.add_patch(rect)
        if wpx == 147:
            lbl = "70° crop\n(147 px)" if i == 0 else f"Copy {i+1}"
            ax.text(curr_x + w / 2, bar_y + bar_h / 2, lbl,
                    ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if i == 0 else "normal", color=NAVY)
        else:
            ax.text(curr_x + w / 2, bar_y + bar_h / 2, "21",
                    ha="center", va="center", fontsize=6.4, color=NAVY)
        if i > 0:
            ax.plot([curr_x, curr_x], [bar_y - 1.3, bar_y + bar_h + 1.3],
                    color=ORANGE, linestyle="--", linewidth=1.3)
        curr_x += w

    ax.text(50, 52.0,
            "6× repeat + slice to 756 px → 5 seams; preserves 10×54 grid & 540 tokens",
            ha="center", va="center", fontsize=7.9, color="#37474F")

    # ---- Divider ----
    ax.plot([2, 98], [46.5, 46.5], color="#ECEFF1", linewidth=1.2)

    # ---- Row 2: Untiled --no_repeat_fov ----
    ax.text(2, 39.5, "Untiled $\\mathcal{T}_4$ (--no_repeat_fov)", fontsize=9.3, fontweight="bold", color=ORANGE, ha="left")
    ax.text(98, 39.5, "140×140 px | 10×10 = 100 tok", fontsize=8.1, color="#37474F", ha="right")

    untiled_w = bar_w * (140.0 / 756.0)
    rect_u = mpatches.Rectangle((bar_x0, 20.0), untiled_w, bar_h,
                                facecolor=ORANGE_LIGHT, edgecolor=ORANGE, linewidth=1.6)
    ax.add_patch(rect_u)
    ax.text(bar_x0 + untiled_w / 2, 20.0 + bar_h / 2, "Single 70°\n(140 px)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#BF360C")

    ghost_x = bar_x0 + untiled_w + 1.4
    ghost_w = bar_w - untiled_w - 1.4
    rect_g = mpatches.Rectangle((ghost_x, 20.0), ghost_w, bar_h,
                                facecolor="#FAFAFA", edgecolor=GRAY_BORDER,
                                linestyle="--", linewidth=1.1)
    ax.add_patch(rect_g)
    ax.text(ghost_x + ghost_w / 2, 20.0 + bar_h / 2 + 2.3,
            "No repeat → 0 seams (44 omitted cols)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=NAVY)
    ax.text(ghost_x + ghost_w / 2, 20.0 + bar_h / 2 - 2.6,
            "5.4× pos_embed shrink & 5.4× fewer tokens ($\\mathcal{T}_4$ only)",
            ha="center", va="center", fontsize=7.1, color="#546E7A")

    # Bottom takeaway pill
    note = mpatches.FancyBboxPatch(
        (2, 2.0), 96, 12.0,
        boxstyle="round,pad=0.5,rounding_size=2",
        facecolor="#FFF8E1", edgecolor="#FFE082", linewidth=1.0
    )
    ax.add_patch(note)
    ax.text(50, 8.0,
            "Confound: removing seams breaks grid consistency solely at $\\mathcal{T}_4$,\n"
            "while LLRD keeps lower blocks anchored to the 10×54 grid.",
            ha="center", va="center", fontsize=7.8, fontweight="bold",
            color="#4E342E", linespacing=1.3)


def draw_panel_results(ax):
    fovs = ["360°", "180°", "90°", "70°"]
    tiled = [87.09, 80.16, 62.58, 55.48]
    untiled = [76.47, 76.45, 60.54, 50.16]
    deltas = ["-10.61%", "-3.70%", "-2.05%", "-5.32%"]
    pvals = ["p=5.6e-161", "p=1.2e-23", "p=8.9e-7", "p=7.8e-35"]

    x = np.arange(len(fovs))
    width = 0.37

    bars_t = ax.bar(x - width / 2, tiled, width,
                    label="LLRD $\\mathcal{T}_4$ (Tiled 10×54)",
                    color=TEAL, edgecolor=NAVY, linewidth=0.6, zorder=3)
    bars_u = ax.bar(x + width / 2, untiled, width,
                    label="LLRD $\\mathcal{T}_4$ + --no_repeat_fov (10×10)",
                    color=ORANGE, edgecolor=NAVY, linewidth=0.6, zorder=3)

    ax.set_title("(b) Paired Evaluation (seed=42, N=8,884)",
                 color=NAVY, pad=7, loc="left", fontsize=10.5)
    ax.set_ylabel("Recall@1 (%)", fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(fovs, fontweight="bold", fontsize=9.8)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Bar value annotations
    for b in bars_t:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 - 0.01, h + 1.2, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    for b in bars_u:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + 0.01, h + 1.2, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=ORANGE)

    # Delta + McNemar brackets above each pair
    for i in range(len(fovs)):
        top_y = max(tiled[i], untiled[i]) + 8.0
        ax.plot([x[i] - width / 2, x[i] + width / 2], [top_y, top_y],
                color=NAVY, linewidth=0.95, zorder=4)
        ax.text(x[i], top_y + 1.0, f"$\\Delta$={deltas[i]}\n({pvals[i]})",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                color=NAVY, linespacing=1.12)

    ax.legend(loc="upper right", fontsize=7.7, framealpha=0.96)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./presentation_visuals",
    )
    args = parser.parse_args()

    setup_style()
    fig, (ax_geo, ax_res) = plt.subplots(
        1, 2, figsize=(12.4, 3.55),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.23}
    )

    draw_panel_geometry(ax_geo)
    draw_panel_results(ax_res)

    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = os.path.join(args.out_dir, f"fig_app3_tiling_probe.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
