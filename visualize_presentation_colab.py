"""
Colab visual generator aligned with final slide & report design:
  1) Main-deck slide figure (when ConvNeXt checkpoint is available):
       fig_slide_convnext_vs_dinov2_70fov.{png,pdf}
       - Layout: 2 queries x 2 models (4 rows) + Col 0 (70° crop + GT Sat), Cols 1-5 (Top-5 matches)
       - Query A: randomly sampled from (ConvNeXt Rank==1, DINOv2 S8 Rank>1)
       - Query B: randomly sampled from (Both Rank==1)  [also saves _s8win variant if desired]
       - Labels use GT rank (e.g. "GT rank 1" or "GT not in top-5 (rank 37)") -- NO cosine sims!
       - Large fonts (>=24 px at 1920x1080 slide scale) + explicit sampling note.
       - Also saves a 10-sample contact sheet of (ConvNeXt Rank==1, DINOv2 S8 Rank>1) to inspect visual patterns.
  2) Final report figure (always runs using S8 LoRA):
       fig_report_fov_sweep_s8.{png,pdf}
       - Columns: 360° -> 180° -> 90° -> 70° for the same location(s) on Final S8 LoRA
       - Top row: actual FoV crop; Bottom row: S8 Top-1 retrieval + GT rank progression.
       - Selects locations where GT rank degrades monotonically as FoV narrows (1 -> ... -> >5).

Usage on Colab (~2-3 min):
  !python visualize_presentation_colab.py \
      --repo_dir /content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned \
      --data_folder /content/dataset/cvusa \
      --convnext_ckpt auto \
      --out_dir /content/drive/MyDrive/cmp784_project/HCL_Geo_runs/presentation_visuals
"""

import argparse
import glob
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches


TEAL = "#00897B"
ORANGE = "#E65100"
NAVY = "#1B2A4A"
GREEN_WIN = "#15803D"
RED_FAIL = "#DC2626"


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 13,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def prepare_fov_query_tensor(raw_rgb, val_transform, shift_frac, fov_deg, grd_hw=(140, 756), random_shift=True):
    """Creates HCL-Geo tiled input tensor (3, H, W) + raw crop preview for any FoV."""
    H_grd, W_grd = grd_hw
    grd_width = int(fov_deg / 360.0 * W_grd)
    shift_px = int(shift_frac * W_grd) if random_shift else 0

    pano_vis = cv2.resize(raw_rgb, (W_grd, H_grd), interpolation=cv2.INTER_AREA)
    cols = (np.arange(W_grd) - shift_px) % W_grd
    crop_cols = cols[:grd_width]
    crop_vis = pano_vis[:, crop_cols, :]

    pano_tensor = val_transform(image=raw_rgb)["image"]
    j = torch.arange(0, W_grd)
    query_crop = pano_tensor[:, :, ((j - shift_px) % W_grd)[:grd_width]]

    if fov_deg == 360:
        tiled = query_crop
    elif fov_deg == 270:
        tiled = query_crop.repeat(1, 1, 2)[:, :, :W_grd]
    elif fov_deg == 180:
        tiled = query_crop.repeat(1, 1, 2)
    elif fov_deg == 90:
        tiled = query_crop.repeat(1, 1, 4)
    elif fov_deg == 70:
        tiled = query_crop.repeat(1, 1, 6)[:, :, :W_grd]
    else:
        reps = int(np.ceil(W_grd / max(1, grd_width)))
        tiled = query_crop.repeat(1, 1, reps)[:, :, :W_grd]

    return tiled, pano_vis, crop_vis, shift_px, grd_width


def find_convnext_checkpoint(convnext_ckpt_arg):
    if convnext_ckpt_arg and convnext_ckpt_arg.lower() not in ("auto", "none", ""):
        if os.path.exists(convnext_ckpt_arg):
            return convnext_ckpt_arg
        raise FileNotFoundError(f"Explicit --convnext_ckpt not found: {convnext_ckpt_arg}")
    if convnext_ckpt_arg and convnext_ckpt_arg.lower() == "none":
        return None

    candidates = [
        "/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa/review/best_model.pth",
        "/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa/70/best_model.pth",
        "/content/drive/MyDrive/HCL_Geo_runs/cvusa/review/best_model.pth",
        "/content/drive/MyDrive/HCL_Geo_runs/cvusa/70/best_model.pth",
    ]
    for pattern in [
        "/content/drive/MyDrive/cmp784_project/**/*convnext*.pth",
        "/content/drive/MyDrive/HCL_Geo_runs/**/*convnext*.pth",
        "/content/drive/MyDrive/cmp784_project/**/cvusa/*/best_model.pth",
    ]:
        candidates.extend(sorted(glob.glob(pattern, recursive=True)))
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_convnext_model(ckpt_path, model_name, img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]

    is_stage2 = any(k.startswith("last_expert_70") or k.startswith("classifier.") for k in sd.keys())
    if is_stage2:
        model = TimmModel_Review_Share(
            model_name, pretrained=False, img_size=img_size, continue_learn=None, num_expert_blocks=1, use_lora=False
        )
        label = "ConvNeXt-B (Stage II)"
    else:
        model = TimmModel_Contin_Share(
            model_name, pretrained=False, img_size=img_size, continue_learn=None, use_lora=False
        )
        label = "ConvNeXt-B (Stage I)"
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"   Loaded {label} from {ckpt_path} | missing={len(missing)}, unexpected={len(unexpected)}")
    return model.to(device).eval(), label


@torch.no_grad()
def extract_gallery(model, ref_loader, device):
    feats, labels = [], []
    for img, ids in ref_loader:
        img = img.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            feat = F.normalize(model(img, mode=False), dim=-1)
        feats.append(feat.float().cpu())
        labels.append(ids.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def batched_eval_topk(model, query_tensors, sat_gallery, sat_labels, gt_labels, device, k=5, batch_size=128):
    q_feats = []
    for i in range(0, len(query_tensors), batch_size):
        batch = torch.stack(query_tensors[i:i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            f = F.normalize(model(batch, mode=True), dim=-1)
        q_feats.append(f.float().cpu())
    q_feats = torch.cat(q_feats, dim=0)

    sims = q_feats @ sat_gallery.T
    _, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)

    id2gal = {int(lbl): idx for idx, lbl in enumerate(sat_labels.tolist())}
    ranks = []
    for i, gt_lbl in enumerate(gt_labels):
        g_idx = id2gal[int(gt_lbl)]
        gt_sim = sims[i, g_idx]
        ranks.append(int((sims[i] > gt_sim).sum().item()) + 1)
    return ranks, topk_idx.numpy()


def add_border(ax, color, lw=4.0):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(lw)
    ax.set_xticks([])
    ax.set_yticks([])


def fmt_short_rank(rank):
    if rank == 1:
        return "Rank 1 ✓"
    return f"Rank {rank}"


def render_slide_convnext_vs_dinov2(
    query_records, df_val, sat_labels, data_folder, out_dir, conv_label,
    filename_stem="fig_qual_70fov_q1", sampling_note="", show_suptitle=False
):
    """
    Tight, large-image layout (typically 1 query per figure):
      Col 0 : 70° Ground Query (top) & Ground-Truth Satellite (bottom)
      Col 1 : Model label + GT rank badge
      Cols 2..6 : Top-5 retrieved satellite tiles packed closely edge-to-edge with short headers.
    """
    n_q = len(query_records)
    fig_h = (4.10 * n_q) if not show_suptitle else (4.35 * n_q + 0.45)
    fig = plt.figure(figsize=(11.8, fig_h), facecolor="white")
    top_margin = (0.93 if n_q == 1 else 0.96) if not show_suptitle else (0.90 if n_q <= 2 else 0.95)
    outer = GridSpec(
        n_q, 1, figure=fig, hspace=0.20,
        left=0.015, right=0.985, top=top_margin, bottom=0.02
    )

    conv_short = "ConvNeXt-B"
    for q_idx, rec in enumerate(query_records):
        inner = outer[q_idx].subgridspec(
            2, 7,
            width_ratios=[1.05, 0.72, 1.0, 1.0, 1.0, 1.0, 1.0],
            wspace=0.03, hspace=0.14,
        )

        # Col 0 Top: 70° Query crop
        ax_q = fig.add_subplot(inner[0, 0])
        ax_q.imshow(rec["crop_vis"])
        ax_q.set_title(f"{rec['short_tag']}", fontsize=11.5, fontweight="bold", color=NAVY, pad=3)
        add_border(ax_q, NAVY, lw=2.8)

        # Col 0 Bottom: Ground-Truth Satellite
        ax_gt = fig.add_subplot(inner[1, 0])
        gt_rgb = cv2.cvtColor(cv2.imread(os.path.join(data_folder, df_val.loc[rec["val_idx"], "sat"])), cv2.COLOR_BGR2RGB)
        ax_gt.imshow(gt_rgb)
        ax_gt.set_title("Ground Truth", fontsize=11.5, fontweight="bold", color=GREEN_WIN, pad=3)
        add_border(ax_gt, GREEN_WIN, lw=3.5)

        model_rows = [
            (0, conv_short, ORANGE, rec["conv_rank"], rec["conv_top5_idx"]),
            (1, "DINOv2 S8", TEAL,   rec["s8_rank"],   rec["s8_top5_idx"]),
        ]
        for r_i, m_name, m_col, rank, top5_idx in model_rows:
            ax_lbl = fig.add_subplot(inner[r_i, 1])
            ax_lbl.axis("off")
            rank_col = GREEN_WIN if rank == 1 else RED_FAIL
            ax_lbl.text(0.5, 0.62, m_name, ha="center", va="center", fontsize=11.5, fontweight="bold", color=m_col)
            ax_lbl.text(
                0.5, 0.34, fmt_short_rank(rank),
                ha="center", va="center", fontsize=11.0, fontweight="bold", color=rank_col,
                bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDF4" if rank == 1 else "#FEF2F2", ec=rank_col, lw=1.2)
            )

            for k in range(5):
                ax = fig.add_subplot(inner[r_i, k + 2])
                gal_idx = int(top5_idx[k])
                is_gt = (int(sat_labels[gal_idx]) == rec["gt_label"])
                sat_rgb = cv2.cvtColor(
                    cv2.imread(os.path.join(data_folder, df_val.loc[gal_idx, "sat"])), cv2.COLOR_BGR2RGB
                )
                ax.imshow(sat_rgb)
                add_border(ax, GREEN_WIN if is_gt else RED_FAIL, lw=4.8 if is_gt else 2.2)
                tcol = GREEN_WIN if is_gt else "#475569"
                lbl = f"#{k + 1} ✓" if is_gt else f"#{k + 1}"
                ax.set_title(lbl, fontsize=11.5, fontweight="bold", color=tcol, pad=2)

    if show_suptitle:
        title = f"70° FoV Top-5 Retrieval: ConvNeXt-B vs. DINOv2 S8 ({n_q} {'Query' if n_q == 1 else 'Queries'})"
        if sampling_note:
            title += f"  —  {sampling_note}"
        fig.suptitle(title, fontsize=13.2, fontweight="bold", color=NAVY, y=0.975 if n_q <= 2 else 0.99)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"{filename_stem}.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"[Saved] {out_p}")
    plt.close(fig)


def render_pattern_sheet(records, df_val, data_folder, out_dir):
    """Saves up to 10 (ConvNeXt✓, DINOv2✗) queries so you can inspect if failures share a visual pattern."""
    show = records[:10]
    if not show:
        return
    cols = 5
    rows = int(np.ceil(len(show) / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(15, 4.8 * rows))
    axes = np.atleast_2d(axes)
    for idx, rec in enumerate(show):
        r, c = (idx // cols) * 2, idx % cols
        axes[r, c].imshow(rec["crop_vis"])
        axes[r, c].set_title(f"ID {rec['gt_label']} (S8 rank {rec['s8_rank']})", fontsize=10, fontweight="bold")
        add_border(axes[r, c], ORANGE, lw=2.2)

        gt_rgb = cv2.cvtColor(cv2.imread(os.path.join(data_folder, df_val.loc[rec["val_idx"], "sat"])), cv2.COLOR_BGR2RGB)
        axes[r + 1, c].imshow(gt_rgb)
        axes[r + 1, c].set_title("GT Satellite (Conv rank 1)", fontsize=10, color=GREEN_WIN)
        add_border(axes[r + 1, c], GREEN_WIN, lw=2.2)

    for idx in range(len(show), rows * cols):
        r, c = (idx // cols) * 2, idx % cols
        axes[r, c].axis("off"); axes[r + 1, c].axis("off")

    fig.suptitle(f"Pattern Check: {len(show)} Random 70° Queries Where ConvNeXt-B Succeeds (Rank 1) & DINOv2 S8 Fails",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"fig_pattern_conv_only_wins.{ext}")
        fig.savefig(out_p, dpi=300)
        print(f"[Saved] {out_p}")
    plt.close(fig)


def render_report_fov_sweep(sweep_records, df_val, sat_labels, data_folder, out_dir):
    """
    Report figure: columns 360° -> 180° -> 90° -> 70° for the same location(s) on Final S8 LoRA.
    Col 0 shows Ground-Truth Satellite; Cols 1..4 show Crop (top) & S8 Top-1 Retrieval + GT rank (bottom).
    """
    fovs = [360, 180, 90, 70]
    n = len(sweep_records)
    fig = plt.figure(figsize=(16.5, 4.7 * n))
    outer = GridSpec(n, 1, figure=fig, hspace=0.40)

    for idx, rec in enumerate(sweep_records):
        inner = outer[idx].subgridspec(2, 5, width_ratios=[1.0, 1.35, 1.15, 1.0, 1.0], wspace=0.14, hspace=0.30)

        # Col 0: Full 360 reference context & GT Sat
        ax_gt = fig.add_subplot(inner[1, 0])
        gt_rgb = cv2.cvtColor(cv2.imread(os.path.join(data_folder, df_val.loc[rec["val_idx"], "sat"])), cv2.COLOR_BGR2RGB)
        ax_gt.imshow(gt_rgb)
        ax_gt.set_title("Ground-Truth\nSatellite", fontsize=11.5, fontweight="bold", color=GREEN_WIN, pad=5)
        add_border(ax_gt, GREEN_WIN, lw=3.2)

        ax_pano = fig.add_subplot(inner[0, 0])
        ax_pano.imshow(rec["full_pano_vis"])
        ax_pano.set_title(f"Loc #{idx + 1} (ID {rec['gt_label']})\nHeading Shift {rec['shift_deg']:.0f}°",
                          fontsize=11.5, fontweight="bold", color=NAVY, pad=5)
        add_border(ax_pano, NAVY, lw=2.2)

        for col_i, fov in enumerate(fovs, start=1):
            step = rec["fov_results"][fov]
            # Top row: actual FoV crop
            ax_c = fig.add_subplot(inner[0, col_i])
            ax_c.imshow(step["crop_vis"])
            ax_c.set_title(f"FoV = {fov}° Ground Query", fontsize=12.0, fontweight="bold", color=NAVY, pad=5)
            add_border(ax_c, NAVY, lw=2.2)

            # Bottom row: S8 LoRA Top-1 + GT rank
            ax_r = fig.add_subplot(inner[1, col_i])
            top1_idx = int(step["top1_idx"])
            rank = int(step["rank"])
            is_gt = (int(sat_labels[top1_idx]) == rec["gt_label"])
            sat_rgb = cv2.cvtColor(
                cv2.imread(os.path.join(data_folder, df_val.loc[top1_idx, "sat"])), cv2.COLOR_BGR2RGB
            )
            ax_r.imshow(sat_rgb)
            add_border(ax_r, GREEN_WIN if is_gt else RED_FAIL, lw=4.0 if is_gt else 2.5)
            mark = "✓ GT" if is_gt else "✗"
            tcol = GREEN_WIN if is_gt else RED_FAIL
            ax_r.set_title(f"S8 Top-1 ({mark})\nGT rank {rank}", fontsize=12.0, fontweight="bold", color=tcol, pad=5)

    fig.suptitle(
        "Final DINOv2 S8 LoRA FoV Sweep (360° → 180° → 90° → 70°): Retrieval Degradation as Context Narrows",
        fontsize=14.5, fontweight="bold", color=NAVY, y=1.02,
    )
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"fig_report_fov_sweep_s8.{ext}")
        fig.savefig(out_p, dpi=300)
        print(f"[Saved] {out_p}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_dir", default="/content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned", type=str)
    parser.add_argument("--data_folder", default="/content/dataset/cvusa", type=str)
    parser.add_argument(
        "--s8_lora_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage2_review_from_llrd_lora/review/best_model.pth",
        type=str,
    )
    parser.add_argument("--convnext_ckpt", default="auto", type=str,
                        help="Path to ConvNeXt Stage I or II checkpoint, 'auto' to search Drive, or 'none'.")
    parser.add_argument("--convnext_model", default="convnext_base.fb_in22k_ft_in1k_384", type=str)
    parser.add_argument("--convnext_img_size", default=384, type=int)
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/presentation_visuals",
        type=str,
    )
    parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", type=str)
    parser.add_argument("--img_size", default=378, type=int)
    parser.add_argument("--scan_limit", default=1500, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--fixed_north", action="store_true",
                        help="Use fixed 0° crops below 360° (matching CVUSADatasetEval quirk) instead of random heading.")
    args = parser.parse_args()

    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    from HCL_Geo.dataset.cvusa_fov_360_180_70 import CVUSADatasetEval
    from HCL_Geo.transforms import get_transforms_val
    from HCL_Geo.utils import setup_system
    from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share, TimmModel_Review_Share

    setup_plot_style()
    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_rand_heading = not args.fixed_north

    print("1. Loading Final DINOv2 S8 LoRA...")
    s8_lora = TimmModel_Review_Share(
        args.model, pretrained=False, img_size=args.img_size, continue_learn=None,
        num_expert_blocks=1, use_lora=True, lora_r=16, lora_alpha=32.0
    )
    sd_s8 = torch.load(args.s8_lora_ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd_s8, dict) and "model_state_dict" in sd_s8:
        sd_s8 = sd_s8["model_state_dict"]
    s8_lora.load_state_dict(sd_s8, strict=True)
    s8_lora = s8_lora.to(device).eval()

    data_cfg = s8_lora.get_config()
    sat_transform, grd_transform = get_transforms_val((args.img_size, args.img_size), (140, 756),
                                                      mean=data_cfg["mean"], std=data_cfg["std"])
    ref_ds = CVUSADatasetEval(data_folder=args.data_folder, split="val", img_type="reference", transforms=sat_transform)
    ref_loader = DataLoader(ref_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    s8_gal, sat_labels = extract_gallery(s8_lora, ref_loader, device)
    df_val = ref_ds.df.reset_index(drop=True)

    conv_ckpt = find_convnext_checkpoint(args.convnext_ckpt)
    conv_model, conv_label, conv_sat_t, conv_grd_t, conv_gal = None, None, None, None, None
    if conv_ckpt:
        conv_model, conv_label = load_convnext_model(
            conv_ckpt, args.convnext_model, args.convnext_img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share
        )
        c_cfg = conv_model.get_config()
        conv_sat_t, conv_grd_t = get_transforms_val(
            (args.convnext_img_size, args.convnext_img_size), (140, 768), mean=c_cfg["mean"], std=c_cfg["std"]
        )
        conv_ref_ds = CVUSADatasetEval(data_folder=args.data_folder, split="val", img_type="reference", transforms=conv_sat_t)
        conv_ref_loader = DataLoader(conv_ref_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        conv_gal, _ = extract_gallery(conv_model, conv_ref_loader, device)
    else:
        print("   [Notice] No ConvNeXt checkpoint found. Upload ConvNeXt best_model.pth & pass --convnext_ckpt for the ConvNeXt-vs-DINOv2 slide figure.")

    rng = np.random.RandomState(args.seed)
    cand_indices = rng.permutation(len(df_val))[:args.scan_limit]
    prepared, q70_list, cq70_list, gt_labels = [], [], [], []
    q360_list, q180_list, q90_list = [], [], []

    print(f"2. Preparing {args.scan_limit} seeded queries (random_heading={use_rand_heading})...")
    for val_idx in cand_indices:
        bgr = cv2.imread(os.path.join(args.data_folder, df_val.loc[val_idx, "ground"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        shift_frac = float(rng.uniform(0.0, 1.0))

        t360, pvis, c360, _, _ = prepare_fov_query_tensor(rgb, grd_transform, shift_frac, 360, (140, 756), use_rand_heading)
        t180, _, c180, _, _ = prepare_fov_query_tensor(rgb, grd_transform, shift_frac, 180, (140, 756), use_rand_heading)
        t90, _, c90, _, _ = prepare_fov_query_tensor(rgb, grd_transform, shift_frac, 90, (140, 756), use_rand_heading)
        t70, _, c70, _, _ = prepare_fov_query_tensor(rgb, grd_transform, shift_frac, 70, (140, 756), use_rand_heading)

        q360_list.append(t360); q180_list.append(t180); q90_list.append(t90); q70_list.append(t70)
        gt_labels.append(int(df_val.loc[val_idx, "idx"]))
        if conv_model is not None:
            ct70, _, _, _, _ = prepare_fov_query_tensor(rgb, conv_grd_t, shift_frac, 70, (140, 768), use_rand_heading)
            cq70_list.append(ct70)

        prepared.append({
            "val_idx": int(val_idx),
            "gt_label": int(df_val.loc[val_idx, "idx"]),
            "shift_deg": shift_frac * 360.0 if use_rand_heading else 0.0,
            "full_pano_vis": pvis,
            "crop_vis": c70,
            "crops": {360: c360, 180: c180, 90: c90, 70: c70},
        })

    # Always compute Report FoV Sweep on S8 LoRA
    print("3. Evaluating S8 LoRA across [360°, 180°, 90°, 70°] for Report FoV Sweep...")
    r360, i360 = batched_eval_topk(s8_lora, q360_list, s8_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)
    r180, i180 = batched_eval_topk(s8_lora, q180_list, s8_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)
    r90,  i90  = batched_eval_topk(s8_lora, q90_list,  s8_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)
    r70,  i70  = batched_eval_topk(s8_lora, q70_list,  s8_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)

    sweep_cands = []
    for i, rec in enumerate(prepared):
        rec["s8_rank"], rec["s8_top5_idx"] = r70[i], i70[i]
        rec["fov_results"] = {
            360: {"crop_vis": rec["crops"][360], "rank": r360[i], "top1_idx": i360[i][0]},
            180: {"crop_vis": rec["crops"][180], "rank": r180[i], "top1_idx": i180[i][0]},
            90:  {"crop_vis": rec["crops"][90],  "rank": r90[i],  "top1_idx": i90[i][0]},
            70:  {"crop_vis": rec["crops"][70],  "rank": r70[i],  "top1_idx": i70[i][0]},
        }
        if r360[i] == 1 and r180[i] == 1 and 2 <= r90[i] <= 15 and 8 <= r70[i] <= 80 and r90[i] < r70[i]:
            sweep_cands.append(rec)

    if len(sweep_cands) < 2:
        sweep_cands = [r for i, r in enumerate(prepared) if r360[i] == 1 and r70[i] > 5]
    render_report_fov_sweep(sweep_cands[:2], df_val, sat_labels, args.data_folder, args.out_dir)

    # Main Deck ConvNeXt vs DINOv2 figure (when ConvNeXt checkpoint exists)
    if conv_model is not None:
        print("4. Evaluating ConvNeXt-B at 70° on the identical queries...")
        cr70, ci70 = batched_eval_topk(conv_model, cq70_list, conv_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)
        conv_only, both_right, s8_only, both_wrong = [], [], [], []
        for i, rec in enumerate(prepared):
            rec["conv_rank"], rec["conv_top5_idx"] = cr70[i], ci70[i]
            if cr70[i] == 1 and r70[i] > 1:
                conv_only.append(rec)
            elif cr70[i] == 1 and r70[i] == 1:
                both_right.append(rec)
            elif cr70[i] > 1 and r70[i] == 1:
                s8_only.append(rec)
            else:
                both_wrong.append(rec)

        print(f"   70° Outcome Breakdown (N={len(prepared)}): Conv-only={len(conv_only)}, Both✓={len(both_right)}, S8-only={len(s8_only)}, Both✗={len(both_wrong)}")
        if conv_only:
            render_pattern_sheet(conv_only, df_val, args.data_folder, args.out_dir)

        if len(conv_only) >= 3 and both_right:
            q1 = dict(conv_only[0]); q1["short_tag"] = f"Q1 · ID {conv_only[0]['gt_label']}"
            q2 = dict(both_right[0]); q2["short_tag"] = f"Q2 · ID {both_right[0]['gt_label']}"
            q3 = dict(conv_only[1]); q3["short_tag"] = f"Q3 · ID {conv_only[1]['gt_label']}"
            q4 = dict(conv_only[2]); q4["short_tag"] = f"Q4 · ID {conv_only[2]['gt_label']}"
            if s8_only:
                q5 = dict(s8_only[0]); q5["short_tag"] = f"Q5 · ID {s8_only[0]['gt_label']}"
                q5_stem = "fig_qual_70fov_q5_dino_win"
            elif len(conv_only) >= 4:
                q5 = dict(conv_only[3]); q5["short_tag"] = f"Q5 · ID {conv_only[3]['gt_label']}"
                q5_stem = "fig_qual_70fov_q5_conv_win"
            else:
                q5 = dict(both_right[1]); q5["short_tag"] = f"Q5 · ID {both_right[1]['gt_label']}"
                q5_stem = "fig_qual_70fov_q5_both_win"

            single_specs = [
                (q1, "fig_qual_70fov_q1_conv_win"),
                (q2, "fig_qual_70fov_q2_both_win"),
                (q3, "fig_qual_70fov_q3_conv_win"),
                (q4, "fig_qual_70fov_q4_conv_win"),
                (q5, q5_stem),
            ]
            note = f"Seeded val={args.seed}, N={len(prepared)}"
            for q_rec, stem in single_specs:
                render_slide_convnext_vs_dinov2(
                    [q_rec], df_val, sat_labels, args.data_folder, args.out_dir, conv_label,
                    filename_stem=stem, sampling_note=note, show_suptitle=False,
                )
        else:
            print("   [Notice] Need at least 3 Conv-only and 1 Both-right sample; increase --scan_limit.")

    print("Done!")


if __name__ == "__main__":
    main()
