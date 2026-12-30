"""
Generate Appendix A two-page qualitative 70-deg FoV comparison figures (3 queries per page):
  1) fig_appA_page1_conv_wins.{png,pdf}
       - 3 queries (Q1-Q3) where ConvNeXt-B retrieves GT at Rank 1 and DINOv2 LoRA misses Rank 1.
  2) fig_appA_page2_both_win.{png,pdf}
       - 3 queries (Q4-Q6) where BOTH ConvNeXt-B and DINOv2 LoRA retrieve GT at Rank 1,
         selected specifically so their Top-2..5 distractor candidates differ (<=1 shared candidate).

Layout matches fig_qual_70fov_q1_conv_win.png (3 queries stacked cleanly per page) and uses
"DINOv2 LoRA" labels (no internal S7/S8 labels).

Usage on Colab (~2-3 min):
  !python visualize_appendix_qual_colab.py \
      --repo_dir /content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned \
      --data_folder /content/dataset/cvusa \
      --convnext_ckpt /content/drive/MyDrive/CVGL/cvusa_paper_revised/review/best_model.pth \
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


def prepare_fov_query_tensor(raw_rgb, val_transform, shift_frac, fov_deg=70, grd_hw=(140, 756), random_shift=True):
    """Creates HCL-Geo tiled input tensor (3, H, W) + raw crop preview."""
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

    if fov_deg == 70:
        tiled = query_crop.repeat(1, 1, 6)[:, :, :W_grd]
    elif fov_deg == 360:
        tiled = query_crop
    elif fov_deg == 180:
        tiled = query_crop.repeat(1, 1, 2)
    elif fov_deg == 90:
        tiled = query_crop.repeat(1, 1, 4)
    else:
        reps = int(np.ceil(W_grd / max(1, grd_width)))
        tiled = query_crop.repeat(1, 1, reps)[:, :, :W_grd]

    return tiled, pano_vis, crop_vis


def find_convnext_checkpoint(convnext_ckpt_arg):
    if convnext_ckpt_arg and convnext_ckpt_arg.lower() not in ("auto", "none", ""):
        if os.path.exists(convnext_ckpt_arg):
            return convnext_ckpt_arg
        raise FileNotFoundError(f"Explicit --convnext_ckpt not found: {convnext_ckpt_arg}")

    candidates = [
        "/content/drive/MyDrive/CVGL/cvusa_paper_revised/review/best_model.pth",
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
    raise FileNotFoundError("Could not auto-locate ConvNeXt checkpoint. Pass --convnext_ckpt explicitly.")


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


def render_three_query_page(query_records, df_val, sat_labels, data_folder, out_dir, filename_stem):
    """
    Renders exactly 3 queries stacked vertically in the exact fig_qual_70fov_q1_conv_win style,
    sized cleanly to fit on one Appendix page (3 queries x 2 model rows).
    """
    n_q = len(query_records)
    fig_h = 3.75 * n_q
    fig = plt.figure(figsize=(11.8, fig_h), facecolor="white")
    outer = GridSpec(
        n_q, 1, figure=fig, hspace=0.22,
        left=0.015, right=0.985, top=0.97, bottom=0.02
    )

    for q_idx, rec in enumerate(query_records):
        inner = outer[q_idx].subgridspec(
            2, 7,
            width_ratios=[1.05, 0.78, 1.0, 1.0, 1.0, 1.0, 1.0],
            wspace=0.03, hspace=0.15,
        )

        # Col 0 Top: 70-deg Ground Query crop
        ax_q = fig.add_subplot(inner[0, 0])
        ax_q.imshow(rec["crop_vis"])
        ax_q.set_title(rec["short_tag"], fontsize=11.0, fontweight="bold", color=NAVY, pad=3)
        add_border(ax_q, NAVY, lw=2.8)

        # Col 0 Bottom: Ground-Truth Satellite
        ax_gt = fig.add_subplot(inner[1, 0])
        gt_rgb = cv2.cvtColor(
            cv2.imread(os.path.join(data_folder, df_val.loc[rec["val_idx"], "sat"])),
            cv2.COLOR_BGR2RGB
        )
        ax_gt.imshow(gt_rgb)
        ax_gt.set_title("Ground Truth", fontsize=11.0, fontweight="bold", color=GREEN_WIN, pad=3)
        add_border(ax_gt, GREEN_WIN, lw=3.5)

        model_rows = [
            (0, "ConvNeXt-B",  ORANGE, rec["conv_rank"], rec["conv_top5_idx"]),
            (1, "DINOv2 LoRA", TEAL,   rec["lora_rank"], rec["lora_top5_idx"]),
        ]
        for r_i, m_name, m_col, rank, top5_idx in model_rows:
            ax_lbl = fig.add_subplot(inner[r_i, 1])
            ax_lbl.axis("off")
            rank_col = GREEN_WIN if rank == 1 else RED_FAIL
            ax_lbl.text(0.5, 0.62, m_name, ha="center", va="center",
                        fontsize=11.0, fontweight="bold", color=m_col)
            ax_lbl.text(
                0.5, 0.34, fmt_short_rank(rank),
                ha="center", va="center", fontsize=10.5, fontweight="bold", color=rank_col,
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    fc="#F0FDF4" if rank == 1 else "#FEF2F2",
                    ec=rank_col, lw=1.2
                )
            )

            for k in range(5):
                ax = fig.add_subplot(inner[r_i, k + 2])
                gal_idx = int(top5_idx[k])
                is_gt = (int(sat_labels[gal_idx]) == rec["gt_label"])
                sat_rgb = cv2.cvtColor(
                    cv2.imread(os.path.join(data_folder, df_val.loc[gal_idx, "sat"])),
                    cv2.COLOR_BGR2RGB
                )
                ax.imshow(sat_rgb)
                add_border(ax, GREEN_WIN if is_gt else RED_FAIL, lw=4.8 if is_gt else 2.2)
                tcol = GREEN_WIN if is_gt else "#475569"
                lbl = f"#{k + 1} ✓" if is_gt else f"#{k + 1}"
                ax.set_title(lbl, fontsize=11.0, fontweight="bold", color=tcol, pad=2)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = os.path.join(out_dir, f"{filename_stem}.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"[Saved] {out_p}")
    plt.close(fig)


def describe_selected(label, records, sat_labels):
    print(f"\n=== {label} ===")
    for r in records:
        c_ids = [int(sat_labels[int(idx)]) for idx in r["conv_top5_idx"]]
        l_ids = [int(sat_labels[int(idx)]) for idx in r["lora_top5_idx"]]
        shared_2_5 = sorted(set(c_ids[1:]) & set(l_ids[1:]))
        print(
            f"  {r['short_tag']} (shift={r['shift_deg']:.0f}°) | "
            f"Conv rank={r['conv_rank']} top5={c_ids} | "
            f"LoRA rank={r['lora_rank']} top5={l_ids} | "
            f"shared_in_top2_5={len(shared_2_5)} {shared_2_5}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_dir", default="/content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned", type=str)
    parser.add_argument("--data_folder", default="/content/dataset/cvusa", type=str)
    parser.add_argument(
        "--lora_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage2_review_from_llrd_lora/review/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--convnext_ckpt",
        default="/content/drive/MyDrive/CVGL/cvusa_paper_revised/review/best_model.pth",
        type=str,
    )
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

    print("1. Loading Stage II DINOv2 LoRA...")
    lora_model = TimmModel_Review_Share(
        args.model, pretrained=False, img_size=args.img_size, continue_learn=None,
        num_expert_blocks=1, use_lora=True, lora_r=16, lora_alpha=32.0
    )
    sd = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    lora_model.load_state_dict(sd, strict=True)
    lora_model = lora_model.to(device).eval()

    data_cfg = lora_model.get_config()
    sat_transform, grd_transform = get_transforms_val(
        (args.img_size, args.img_size), (140, 756), mean=data_cfg["mean"], std=data_cfg["std"]
    )
    ref_ds = CVUSADatasetEval(data_folder=args.data_folder, split="val", img_type="reference", transforms=sat_transform)
    ref_loader = DataLoader(ref_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    lora_gal, sat_labels = extract_gallery(lora_model, ref_loader, device)
    df_val = ref_ds.df.reset_index(drop=True)

    print("2. Loading ConvNeXt-B...")
    conv_ckpt = find_convnext_checkpoint(args.convnext_ckpt)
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

    rng = np.random.RandomState(args.seed)
    cand_indices = rng.permutation(len(df_val))[:args.scan_limit]
    prepared, q70_list, cq70_list, gt_labels = [], [], [], []

    print(f"3. Preparing {args.scan_limit} seeded 70° queries (seed={args.seed})...")
    for val_idx in cand_indices:
        bgr = cv2.imread(os.path.join(args.data_folder, df_val.loc[val_idx, "ground"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        shift_frac = float(rng.uniform(0.0, 1.0))

        t70, _, c70 = prepare_fov_query_tensor(rgb, grd_transform, shift_frac, 70, (140, 756), True)
        ct70, _, _ = prepare_fov_query_tensor(rgb, conv_grd_t, shift_frac, 70, (140, 768), True)

        q70_list.append(t70)
        cq70_list.append(ct70)
        gt_labels.append(int(df_val.loc[val_idx, "idx"]))
        prepared.append({
            "val_idx": int(val_idx),
            "gt_label": int(df_val.loc[val_idx, "idx"]),
            "shift_deg": shift_frac * 360.0,
            "crop_vis": c70,
        })

    print("4. Running batched Top-5 retrieval on identical queries...")
    r_lora, i_lora = batched_eval_topk(lora_model, q70_list, lora_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)
    r_conv, i_conv = batched_eval_topk(conv_model, cq70_list, conv_gal, sat_labels, gt_labels, device, k=5, batch_size=args.batch_size)

    conv_only, both_right = [], []
    for i, rec in enumerate(prepared):
        rec["lora_rank"], rec["lora_top5_idx"] = r_lora[i], i_lora[i]
        rec["conv_rank"], rec["conv_top5_idx"] = r_conv[i], i_conv[i]
        if r_conv[i] == 1 and r_lora[i] > 1:
            conv_only.append(rec)
        elif r_conv[i] == 1 and r_lora[i] == 1:
            # Count shared distractors among ranks #2..#5
            c_dist = set(int(sat_labels[int(idx)]) for idx in i_conv[i][1:5])
            l_dist = set(int(sat_labels[int(idx)]) for idx in i_lora[i][1:5])
            rec["top2_5_overlap"] = len(c_dist & l_dist)
            both_right.append(rec)

    if len(conv_only) < 3 or len(both_right) < 3:
        raise RuntimeError(f"Insufficient samples in scan_limit={args.scan_limit}: conv_only={len(conv_only)}, both_right={len(both_right)}")

    # Page 1: 3 ConvNeXt-wins queries (same leading seeded examples)
    page1_recs = []
    for idx, src in enumerate(conv_only[:3]):
        r = dict(src)
        r["short_tag"] = f"Q{idx + 1} · ID {src['gt_label']}"
        page1_recs.append(r)

    # Page 2: 3 Both-win queries prioritizing zero shared distractors in Top-2..5
    both_zero_overlap = [r for r in both_right if r["top2_5_overlap"] == 0]
    chosen_both = both_zero_overlap[:3] if len(both_zero_overlap) >= 3 else sorted(both_right, key=lambda x: x["top2_5_overlap"])[:3]
    page2_recs = []
    for idx, src in enumerate(chosen_both):
        r = dict(src)
        r["short_tag"] = f"Q{idx + 4} · ID {src['gt_label']}"
        page2_recs.append(r)

    describe_selected("Page 1: ConvNeXt-B Wins (Rank 1) vs DINOv2 LoRA Misses Rank 1", page1_recs, sat_labels)
    describe_selected("Page 2: Both Retrieve GT at Rank 1 (Distinct Top-2..5 Distractors)", page2_recs, sat_labels)

    render_three_query_page(page1_recs, df_val, sat_labels, args.data_folder, args.out_dir, "fig_appA_page1_conv_wins")
    render_three_query_page(page2_recs, df_val, sat_labels, args.data_folder, args.out_dir, "fig_appA_page2_both_win")
    print("\nDone!")


if __name__ == "__main__":
    main()
