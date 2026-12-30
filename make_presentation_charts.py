"""
Generate presentation-ready matplotlib figures (#1-#6) for CMP784 Final Presentation
using the Progress Presentation visual palette (Teal #00897B, Orange #E65100, Navy #1B2A4A).

All numbers are taken verbatim from verified training/evaluation logs and seeded runs.
Saves both PNG (300 DPI) and vector PDF to `--out_dir`.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


TEAL = "#00897B"
ORANGE = "#E65100"
NAVY = "#1B2A4A"
SLATE = "#607D8B"
LIGHT_BLUE = "#1E88E5"
GRAY = "#90A4AE"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#CFD8DC",
        "axes.linewidth": 1.0,
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#ECEFF1",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_fig(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300)
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
    plt.close(fig)


def plot_1_stage1_drift(out_dir):
    layers = ["emb", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
    x = np.arange(len(layers))

    old_t1 = [13.703, 27.019, 20.954, 22.061, 18.255, 19.921, 19.174, 17.879, 17.697, 17.211, 16.286, 16.295, 18.112]
    old_t4 = [33.726, 52.164, 43.388, 44.386, 42.045, 43.937, 42.824, 42.250, 41.257, 41.195, 40.031, 39.698, 37.559]

    new_t1 = [0.479, 0.790, 0.859, 1.286, 1.572, 2.342, 3.068, 4.086, 5.513, 7.139, 9.151, 11.801, 16.852]
    new_t2 = [0.727, 1.326, 1.440, 2.152, 2.570, 3.758, 4.980, 6.547, 8.681, 11.665, 15.133, 19.787, 26.368]
    new_t3 = [0.893, 1.677, 1.841, 2.742, 3.297, 4.831, 6.410, 8.485, 11.301, 15.322, 20.272, 26.837, 34.608]
    new_t4 = [1.029, 2.028, 2.259, 3.324, 4.005, 5.944, 7.845, 10.424, 13.973, 18.950, 25.517, 34.169, 44.182]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, old_t4, color=ORANGE, lw=2.6, marker="o", ms=5, label="Old Uniform LR — Final T4 (52.2% @ Block 0)")
    ax.plot(x, old_t1, color=ORANGE, lw=1.6, ls="--", alpha=0.65, label="Old Uniform LR — Teacher T1 (27.0% @ Block 0)")
    ax.plot(x, new_t1, color=TEAL, lw=1.3, ls=":", alpha=0.8, label="New LLRD (0.7) — T1")
    ax.plot(x, new_t2, color=TEAL, lw=1.5, ls="-.", alpha=0.85, label="New LLRD (0.7) — T2")
    ax.plot(x, new_t3, color=TEAL, lw=1.8, ls="--", alpha=0.9, label="New LLRD (0.7) — T3")
    ax.plot(x, new_t4, color=NAVY, lw=2.8, marker="s", ms=5, label="New LLRD (0.7) — Final T4 (2.0% @ Block 0)")

    ax.annotate("52.2%", xy=(1, 52.164), xytext=(1.5, 54.5), color=ORANGE, fontweight="bold", fontsize=10)
    ax.annotate("2.0% (25× less)", xy=(1, 2.028), xytext=(1.7, 6.5), color=NAVY, fontweight="bold", fontsize=10,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax.annotate("44.2%", xy=(12, 44.182), xytext=(10.5, 47.0), color=NAVY, fontweight="bold", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_xlabel("Patch Embedding & Transformer Blocks (0–11)")
    ax.set_ylabel(r"Relative Weight Change $\|\Delta W\|_F / \|W_0\|_F$ (%)")
    ax.set_title("Stage I Weight Drift: Uniform LR vs. Layer-Wise LR Decay (0.7)", pad=14)
    ax.set_ylim(-1, 63)
    ax.grid(axis="y", color="#ECEFF1", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
    save_fig(fig, out_dir, "fig1_stage1_weight_drift")


def plot_2_stage2_convergence(out_dir):
    epochs = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    naive_ft = [68.30, 57.28, 56.57, 58.01, 58.46, 60.02, 60.43, 62.49, 62.76, 64.28, 65.16]
    run_a    = [68.30, 69.49, 69.68, 72.20, 72.41, 72.65, 72.69, 72.97, 73.11, 73.08, 73.16]
    s7_llrd  = [72.46, 75.95, 76.32, 76.25, 76.78, 77.35, 77.64, 78.25, 78.42, 78.53, 79.58]
    s8_lora  = [72.46, 78.50, 79.00, 78.95, 78.82, 78.92, 79.09, 79.16, 79.16, 79.82, 79.87]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(epochs, naive_ft, color=GRAY, lw=2.2, ls="--", marker="x", label="Naive Full FT (Old Stage I, lr=1e-4)")
    ax.plot(epochs, run_a, color=SLATE, lw=2.3, marker="^", ms=5, label="Run A Fair Full FT (Old Stage I, LLRD)")
    ax.plot(epochs, s7_llrd, color=NAVY, lw=2.5, marker="s", ms=5, label="S7 Fair Full FT (New LLRD Stage I)")
    ax.plot(epochs, s8_lora, color=TEAL, lw=2.8, marker="o", ms=5.5, label="S8 LoRA r=16 (New LLRD Stage I)")

    ax.annotate("-11.0 pts LR Shock\n(57.28%)", xy=(4, 57.28), xytext=(6.5, 53.5), color="#546E7A",
                fontsize=9.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#546E7A"))
    ax.annotate("79.87%", xy=(40, 79.87), xytext=(35.5, 81.2), color=TEAL, fontweight="bold", fontsize=10)
    ax.annotate("79.58%", xy=(40, 79.58), xytext=(35.5, 76.3), color=NAVY, fontweight="bold", fontsize=10)

    ax.set_xticks(epochs)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Mean R@1 Across 6 FoVs (%)")
    ax.set_title("Stage II Convergence: Eliminating LR Shock & Lifting LLRD Baselines")
    ax.set_ylim(51, 84)
    ax.grid(axis="y", color="#ECEFF1", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=9)
    save_fig(fig, out_dir, "fig2_stage2_convergence")


def plot_3_fov_comparison(out_dir):
    fovs = ["360°", "180°", "90° (Zero-Shot)", "70°"]
    x = np.arange(len(fovs))
    w = 0.21

    # All seeded CVUSADatasetEval values + Published HCL-Geo
    run_a_seeded = [87.54, 76.76, 53.48, 46.52]
    s7_seeded    = [93.56, 83.30, 61.91, 54.04]
    s8_seeded    = [93.64, 83.75, 62.36, 54.90]
    pub_hcl      = [97.60, 92.40, 75.20, 68.30]
    closed_pct   = ["61% gap\nclosed", "45% gap\nclosed", "41% gap\nclosed", "38% gap\nclosed"]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    w = 0.205
    b1 = ax.bar(x - 1.5*w, run_a_seeded, w, color="#B0BEC5", label="Old Recipe (Run A, Seeded)")
    b2 = ax.bar(x - 0.5*w, s7_seeded,    w, color=NAVY,      label="DINOv2 S7 Full FT (LLRD)")
    b3 = ax.bar(x + 0.5*w, s8_seeded,    w, color=TEAL,      label="DINOv2 S8 LoRA (LLRD)")
    b4 = ax.bar(x + 1.5*w, pub_hcl,      w, color=ORANGE,    label="Published HCL-Geo (ConvNeXt-B)")

    for bars, col in [(b1, "#455A64"), (b2, NAVY), (b3, TEAL), (b4, ORANGE)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color=col)

    for i, txt in enumerate(closed_pct):
        ax.text(x[i], max(s8_seeded[i], pub_hcl[i]) + 6.0, txt, ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.25", fc="#E0F2F1", ec=TEAL, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(fovs)
    ax.set_ylabel("Recall@1 (%)")
    ax.set_title("Q1 Multi-FoV Results: LLRD Closes 38–61% of Gap to ConvNeXt-B")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", color="#ECEFF1", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8.8)
    save_fig(fig, out_dir, "fig3_fov_comparison")


def plot_4_expert_heatmaps(out_dir):
    exps = ["360_know", "360", "180", "70"]
    s7_70 = np.array([
        [0.43,  1.26,  4.21,  1.68],
        [5.83, 30.00, 42.12, 37.85],
        [8.52, 36.21, 50.74, 49.13],
        [14.45, 37.67, 49.39, 49.99],
    ])
    s8_70 = np.array([
        [0.72, 0.03,  0.02,  0.01],
        [0.01, 6.43,  0.01,  0.01],
        [1.05, 9.22, 51.56, 52.08],
        [0.79, 6.61, 51.43, 54.73],
    ])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), sharey=True, gridspec_kw={"wspace": 0.16})
    for ax, mat, title in [
        (axes[0], s7_70, "S7 Full FT @ 70° (Blended: 54.04%)\nMean Router p = [0.00, 0.12, 0.33, 0.55]"),
        (axes[1], s8_70, "S8 LoRA @ 70° (Blended: 54.90%)\nMean Router p = [0.00, 0.00, 0.10, 0.90]"),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=60)
        ax.set_xticks(range(4)); ax.set_xticklabels(exps, rotation=20)
        ax.set_yticks(range(4)); ax.set_yticklabels(exps)
        ax.set_xlabel("Satellite Expert")
        ax.set_title(title, fontsize=10.0, pad=10)
        for i in range(4):
            for j in range(4):
                val = mat[i, j]
                col = "white" if val > 32 else "#1B2A4A"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Query Expert")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.03)
    cbar.set_label("Solo Expert R@1 (%)")
    fig.suptitle("4×4 Expert Alignment @ 70°: LoRA Preserves Exp_70 Intact (54.73%)", fontweight="bold", y=1.03)
    save_fig(fig, out_dir, "fig4_expert_heatmaps_70")


def plot_5_router_probs(out_dir):
    fovs = ["360_know", "360", "270", "180", "90", "70"]
    # S8 LoRA Mean router weights [know, 360, 180, 70]
    p_s8 = np.array([
        [0.338, 0.416, 0.163, 0.083],
        [0.337, 0.416, 0.164, 0.083],
        [0.160, 0.170, 0.541, 0.130],
        [0.001, 0.000, 0.706, 0.293],
        [0.000, 0.000, 0.133, 0.867],
        [0.000, 0.000, 0.102, 0.898],
    ])
    labels = ["Exp 360_know", "Exp 360", "Exp 180", "Exp 70"]
    colors = ["#CFD8DC", ORANGE, LIGHT_BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bottom = np.zeros(len(fovs))
    x = np.arange(len(fovs))
    for k in range(4):
        vals = p_s8[:, k] * 100.0
        ax.bar(x, vals, bottom=bottom, width=0.58, color=colors[k], label=labels[k], edgecolor="white", lw=0.8)
        for i, v in enumerate(vals):
            if v >= 7:
                ax.text(x[i], bottom[i] + v/2, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color="white" if k in (1, 2, 3) else NAVY)
        bottom += vals

    ax.set_xticks(x); ax.set_xticklabels(fovs)
    ax.set_ylabel("Mean Softmax Weight (%)")
    ax.set_title("S8 LoRA Router Weight Distribution Across Test FoVs")
    ax.set_ylim(0, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=9)
    save_fig(fig, out_dir, "fig5_router_weights_s8")


def plot_6_efficiency(out_dir):
    metrics = ["Trainable Params\n(M)", "Resume Checkpoint\n(GB)", "Peak Alloc VRAM\n(GiB)", "Step Time\n(sec/step)"]
    s7_vals = [115.1, 1.40, 13.30, 6.77]
    s8_vals = [1.39,  0.505, 12.29, 6.83]
    deltas  = ["-98.8%\n(82.6× fewer)", "-64%", "-7.6%\n(-1.01 GiB)", "+0.9%\n(parity)"]

    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.6))
    for ax, m, v7, v8, d in zip(axes, metrics, s7_vals, s8_vals, deltas):
        bars = ax.bar(["Full FT\n(S7)", "LoRA\n(S8)"], [v7, v8], color=[NAVY, TEAL], width=0.52)
        ax.set_title(m, fontsize=10, pad=10)
        ax.set_ylim(0, max(v7, v8) * 1.50)
        for bar, val in zip(bars, [v7, v8]):
            fmt = f"{val:.2f}" if val < 20 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width()/2, val + max(v7, v8)*0.02, fmt,
                    ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#263238")
        ax.text(0.5, 0.96, d, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.3, fontweight="bold", color=ORANGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF3E0", ec=ORANGE, lw=0.7))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Q2 Efficiency Trade-off (Batch 128, Gradient Checkpointing, L4 GPU)", fontweight="bold", y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, out_dir, "fig6_efficiency_tradeoff")


def plot_app1_drift_trace(out_dir):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig = plt.figure(figsize=(13.8, 5.5), facecolor="white")
    fig.suptitle(
        "Tracing the Problem: From a Training Collapse to Stage I Drift",
        fontsize=15, fontweight="bold", color=NAVY, y=0.975
    )

    # Four well-separated horizontal panels [left, bottom, width, height]
    panel_x = [0.035, 0.280, 0.525, 0.770]
    panel_w = 0.195

    titles = [
        "1. Symptom (Stage II)",
        "2. Stage II Weight Drift",
        "3. Reading the Pattern",
        "4. Traced to Stage I",
    ]
    for i, (px, t) in enumerate(zip(panel_x, titles)):
        box = FancyBboxPatch(
            (px - 0.010, 0.14), panel_w + 0.020, 0.73,
            boxstyle="round,pad=0.0,rounding_size=0.014",
            transform=fig.transFigure, facecolor="#F7F8FA", edgecolor="#CFD8DC", lw=1.2, zorder=1
        )
        fig.patches.append(box)
        fig.text(px + panel_w / 2, 0.845, t, ha="center", va="top",
                 fontsize=11.0, fontweight="bold", color=NAVY, zorder=10)
        if i < 3:
            arrow = FancyArrowPatch(
                (px + panel_w + 0.013, 0.50), (panel_x[i + 1] - 0.013, 0.50),
                transform=fig.transFigure, arrowstyle="-|>,head_width=5,head_length=6",
                color=ORANGE, lw=2.3, zorder=10
            )
            fig.patches.append(arrow)

    # Panel 1: Naive FT Stage II collapse (Ep 0..80)
    ax1 = fig.add_axes([panel_x[0] + 0.022, 0.27, panel_w - 0.026, 0.45], zorder=5)
    ep = [0, 4, 12, 20, 40, 60, 80]
    r1 = [68.30, 57.28, 58.01, 60.02, 65.16, 70.01, 71.04]
    ax1.axhline(68.30, color=NAVY, ls="--", lw=1.2, alpha=0.75)
    ax1.axvspan(40, 60, color="#FFE0B2", alpha=0.55)
    ax1.plot(ep, r1, color=ORANGE, lw=2.3, marker="o", ms=4.5)
    ax1.annotate("-11.0 pts\n(Ep 4: 57.3%)", xy=(4, 57.28), xytext=(15, 52.8),
                 fontsize=8.2, fontweight="bold", color=ORANGE,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))
    ax1.text(50, 71.8, "Recovers\nEp 40–60", ha="center", fontsize=7.6, color="#BF360C", fontweight="bold")
    ax1.set_ylim(51, 76.5)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.tick_params(labelsize=8)
    ax1.set_xlabel("Epoch", fontsize=8.5)
    ax1.set_ylabel("Mean R@1 (%)", fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    fig.text(panel_x[0] + panel_w / 2, 0.165,
             "70° FoV fell: 47.4% → 43.5–44.6%",
             ha="center", fontsize=8.5, fontweight="bold", color="#37474F", zorder=10)

    # Panel 2: Stage II qkv+proj drift at Block 0, 5, 10
    ax2 = fig.add_axes([panel_x[1] + 0.024, 0.27, panel_w - 0.028, 0.45], zorder=5)
    blks = ["Blk 0", "Blk 5", "Blk 10"]
    x2 = np.arange(3)
    w2 = 0.25
    naive_b = [40.85, 34.56, 31.88]
    lora_b  = [11.92, 12.00, 12.94]
    runa_b  = [0.175, 0.959, 4.62]
    b_n = ax2.bar(x2 - w2, naive_b, w2, color=ORANGE, label="Naive FT")
    b_l = ax2.bar(x2,      lora_b,  w2, color=SLATE,  label="LoRA")
    b_r = ax2.bar(x2 + w2, runa_b,  w2, color=TEAL,   label="Run A (LLRD)")
    for bars, col in [(b_n, ORANGE), (b_l, SLATE), (b_r, TEAL)]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax2.set_xticks(x2); ax2.set_xticklabels(blks, fontsize=8.2)
    ax2.set_ylim(0, 52)
    ax2.tick_params(labelsize=8)
    ax2.set_ylabel(r"$\|\Delta W\| / \|W_0\|$ (%)", fontsize=8.3)
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.text(panel_x[1] + panel_w / 2, 0.165,
             "Stage II shared attention (qkv+proj)",
             ha="center", fontsize=8.3, color="#37474F", zorder=10)

    # Panel 3: Pattern summary (visual slope + key facts)
    ax3 = fig.add_axes([panel_x[2] + 0.024, 0.44, panel_w - 0.028, 0.28], zorder=5)
    all_x = np.arange(11)
    naive_all = [40.85, 34.38, 34.82, 33.78, 34.86, 34.56, 34.40, 33.69, 33.60, 33.07, 31.88]
    runa_all  = [0.18,  0.23,  0.34,  0.47,  0.68,  0.96,  1.36,  1.93,  2.61,  3.55,  4.62]
    ax3.plot(all_x, naive_all, color=ORANGE, lw=2.0, label="Uniform (~35%, Blk 0 max)")
    ax3.plot(all_x, runa_all,  color=TEAL,   lw=2.2, label="Run A (×1.43 / block)")
    ax3.set_xticks([0, 5, 10]); ax3.set_xticklabels(["0", "5", "10"], fontsize=8)
    ax3.set_ylim(-2, 54)
    ax3.tick_params(labelsize=7.8)
    ax3.set_ylabel("Drift (%)", fontsize=8.2)
    ax3.legend(loc="center right", fontsize=6.9, bbox_to_anchor=(1.0, 0.44), frameon=True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    fig.text(panel_x[2] + 0.002, 0.365,
             "• Naive FT rewrites Blk 0 MOST (~35%)\n"
             "• Not weight decay: weights grew ~9%\n"
             "  ($\\|W_f\\|/\\|W_0\\| = 1.08$–$1.10$)\n"
             "• Run A grows $1/0.7 = 1.43\\times$ per blk\n"
             "  $\\Rightarrow$ Adam update tracks LR directly",
             ha="left", va="top", fontsize=7.9, color="#263238", linespacing=1.28, zorder=10)

    # Panel 4: Tracing back to Stage I (vs pretrained DINOv2)
    ax4 = fig.add_axes([panel_x[3] + 0.024, 0.27, panel_w - 0.028, 0.45], zorder=5)
    s1_lbl = ["Patch\nEmb", "Blk 0", "Blk 11"]
    x4 = np.arange(3)
    w4 = 0.34
    t1_old = [13.703, 27.019, 18.112]
    t4_old = [33.726, 52.164, 37.559]
    b1 = ax4.bar(x4 - w4 / 2, t1_old, w4, color=SLATE,  label="Old T1 (Teacher)")
    b2 = ax4.bar(x4 + w4 / 2, t4_old, w4, color=ORANGE, label="Old T4 (Stage I End)")
    for bars, col in [(b1, SLATE), (b2, ORANGE)]:
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)
    ax4.set_xticks(x4); ax4.set_xticklabels(s1_lbl, fontsize=8.1)
    ax4.set_ylim(0, 74)
    ax4.tick_params(labelsize=8)
    ax4.set_ylabel("Drift vs. Pretrained (%)", fontsize=8.0)
    ax4.legend(loc="upper right", fontsize=7.1, frameon=True)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    fig.text(panel_x[3] + panel_w / 2, 0.165,
             "Blk 0 drift already 52.2% before Stage II!",
             ha="center", fontsize=8.1, fontweight="bold", color=ORANGE, zorder=10)

    # Bottom takeaway strip
    bot = FancyBboxPatch(
        (0.025, 0.025), 0.940, 0.082,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure, facecolor="#E0F2F1", edgecolor=TEAL, lw=1.2, zorder=1
    )
    fig.patches.append(bot)
    fig.text(
        0.495, 0.066,
        "Conclusion: Drift started in Stage I and accumulated over 4 tasks. "
        "Fix: Layer-wise LR decay (0.7) in both stages → Block 0 drift: 52% → 2%; +3 to +8 pts per FoV.",
        ha="center", va="center", fontsize=10.1, fontweight="bold", color=NAVY, zorder=10
    )
    fig.savefig(os.path.join(out_dir, "fig_app1_drift_trace.png"), dpi=300)
    fig.savefig(os.path.join(out_dir, "fig_app1_drift_trace.pdf"))
    plt.close(fig)


def plot_app2_expert_drift(out_dir):
    tasks = ["Task 1\n(360_know)", "Task 2\n(360)", "Task 3\n(180)", "Task 4\n(70)"]
    x = np.arange(len(tasks))
    w = 0.25
    naive = [40.430, 35.034, 30.232, 29.936]
    run_a = [30.121, 29.363, 25.808, 24.156]
    lora  = [60.948, 21.801, 15.423, 12.332]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    b1 = ax.bar(x - w, naive, w, color=ORANGE, label="Naive FT (Uniform LR)")
    b2 = ax.bar(x,     run_a, w, color=NAVY,   label="Run A (LLRD Full FT)")
    b3 = ax.bar(x + w, lora,  w, color=TEAL,   label="LoRA (r=16)")

    for bars, col in [(b1, ORANGE), (b2, NAVY), (b3, TEAL)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax.annotate("Teacher expert adapts most\n(shared trunk comes from Task 4)",
                xy=(0 + w + 0.03, 59.5), xytext=(0.72, 54.5),
                fontsize=9.0, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))

    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=10)
    ax.set_ylabel(r"Expert Weight Change $\|\Delta W\|_F / \|W_0\|_F$ (%)", fontsize=10)
    ax.set_title("Stage II Expert Drift by Stage I Curriculum Order", pad=12)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", color="#ECEFF1", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9.3)
    save_fig(fig, out_dir, "fig_app2_expert_drift")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="./presentation_visuals")
    args = parser.parse_args()
    setup_style()
    plot_1_stage1_drift(args.out_dir)
    plot_2_stage2_convergence(args.out_dir)
    plot_3_fov_comparison(args.out_dir)
    plot_4_expert_heatmaps(args.out_dir)
    plot_5_router_probs(args.out_dir)
    plot_6_efficiency(args.out_dir)
    plot_app1_drift_trace(args.out_dir)
    plot_app2_expert_drift(args.out_dir)
    print(f"Saved 8 presentation charts (PNG + PDF) to: {args.out_dir}")


if __name__ == "__main__":
    main()
