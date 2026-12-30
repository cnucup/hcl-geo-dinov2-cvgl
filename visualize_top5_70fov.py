import os
import argparse
import random
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

from HCL_Geo.dataset.cvusa import CVUSADatasetEval
from HCL_Geo.transforms import get_transforms_val
from HCL_Geo.utils import setup_system
from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share


def load_stage1_model(model_name, img_size, ckpt_path, device):
    model = TimmModel_Contin_Share(
        model_name,
        pretrained=False,
        img_size=img_size,
        continue_learn=ckpt_path,
    )
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_gallery_features(model, dataloader, device):
    feats = []
    labels = []
    for img, ids in tqdm(dataloader, desc="Extracting Satellite Gallery (8884)"):
        with autocast():
            img = img.to(device)
            feat = model(img, mode=False)
            feat = F.normalize(feat, dim=-1)
        feats.append(feat.cpu().to(torch.float32))
        labels.append(ids.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def prepare_70fov_query_tensor(raw_rgb, val_transform, shift_frac, fov_deg=70):
    """
    Applies the exact CVUSA validation resize + normalization, then circularly shifts
    by shift_frac in [0, 1) and crops 70-deg FoV, tiling x6 to match HCL-Geo protocol.
    Also returns the un-normalized RGB crop and panorama with bounding box for plotting.
    """
    H_grd, W_grd = 140, 756
    grd_width = int(fov_deg / 360.0 * W_grd)  # 147 pixels for 70 deg
    shift_px = int(shift_frac * W_grd)

    # Resize raw panorama for clean visualization
    pano_vis = cv2.resize(raw_rgb, (W_grd, H_grd), interpolation=cv2.INTER_AREA)
    cols = (np.arange(W_grd) - shift_px) % W_grd
    crop_cols = cols[:grd_width]
    crop_vis = pano_vis[:, crop_cols, :]

    # Transform tensor for model input
    tensor_img = val_transform(image=raw_rgb)["image"]  # (3, 140, 756)
    j = torch.arange(0, W_grd)
    query_crop = tensor_img[:, :, ((j - shift_px) % W_grd)[:grd_width]]
    query_tiled = query_crop.repeat(1, 1, 6)[:, :, :W_grd]  # (3, 140, 756)

    start_col = int(crop_cols[0])
    return query_tiled, pano_vis, crop_vis, start_col, grd_width


def add_colored_border(ax, is_correct, linewidth=4.5):
    color = "#16a34a" if is_correct else "#dc2626"  # Green for right, Red for wrong
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(linewidth)
    ax.set_xticks([])
    ax.set_yticks([])


def render_comparison_figure(
    selected_records,
    df_val,
    data_folder,
    out_path_prefix,
    title_suffix="",
):
    """
    Renders a 5-sample comparison figure.
    For each sample, there are 2 rows:
      - Top row:    70-deg Query Crop (with heading shift) + Teacher Top-5 Satellite Matches
      - Bottom row: Ground-Truth Satellite Image           + 70-FoV Model Top-5 Satellite Matches
    """
    num_samples = len(selected_records)
    fig = plt.figure(figsize=(18, 4.4 * num_samples), dpi=200)
    outer_gs = GridSpec(num_samples, 1, figure=fig, hspace=0.32)

    for s_idx, rec in enumerate(selected_records):
        inner_gs = outer_gs[s_idx].subgridspec(
            2, 6, width_ratios=[1.25, 1, 1, 1, 1, 1], wspace=0.14, hspace=0.28
        )

        # Top-left: 70-deg Ground Query Crop (plus small inset or label of shift)
        ax_q = fig.add_subplot(inner_gs[0, 0])
        ax_q.imshow(rec["crop_vis"])
        ax_q.set_title(
            f"Sample #{s_idx + 1} (ID: {rec['gt_label']})\n70° Ground Query (Shift: {rec['shift_deg']:.0f}°)",
            fontsize=9.5,
            fontweight="bold",
            pad=4,
        )
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for spine in ax_q.spines.values():
            spine.set_visible(True)
            spine.set_color("#2563eb")
            spine.set_linewidth(2.5)

        # Bottom-left: Ground-Truth Satellite Image
        gt_sat_path = os.path.join(data_folder, df_val.loc[rec["val_idx"], "sat"])
        gt_sat_rgb = cv2.cvtColor(cv2.imread(gt_sat_path), cv2.COLOR_BGR2RGB)
        ax_gt = fig.add_subplot(inner_gs[1, 0])
        ax_gt.imshow(gt_sat_rgb)
        ax_gt.set_title("Ground-Truth Satellite", fontsize=9.5, fontweight="bold", color="#16a34a", pad=4)
        add_colored_border(ax_gt, is_correct=True, linewidth=3.0)

        # Row 0 (Cols 1..5): Teacher Top-5 Matches
        for k in range(5):
            ax_t = fig.add_subplot(inner_gs[0, k + 1])
            match_val_idx = rec["tea_top5_indices"][k]
            sim_score = rec["tea_top5_scores"][k]
            is_right = (rec["tea_top5_labels"][k] == rec["gt_label"])

            sat_path = os.path.join(data_folder, df_val.loc[match_val_idx, "sat"])
            sat_rgb = cv2.cvtColor(cv2.imread(sat_path), cv2.COLOR_BGR2RGB)
            ax_t.imshow(sat_rgb)
            add_colored_border(ax_t, is_correct=is_right, linewidth=4.0)

            tag = "✓ GT" if is_right else "✗"
            title_color = "#15803d" if is_right else "#b91c1c"
            prefix = "Teacher | " if k == 0 else ""
            ax_t.set_title(
                f"{prefix}Top-{k + 1} ({tag})\nSim: {sim_score:.4f}",
                fontsize=9,
                fontweight="bold",
                color=title_color,
                pad=3,
            )

        # Row 1 (Cols 1..5): 70-FoV Tuned Student Top-5 Matches
        for k in range(5):
            ax_s = fig.add_subplot(inner_gs[1, k + 1])
            match_val_idx = rec["stu_top5_indices"][k]
            sim_score = rec["stu_top5_scores"][k]
            is_right = (rec["stu_top5_labels"][k] == rec["gt_label"])

            sat_path = os.path.join(data_folder, df_val.loc[match_val_idx, "sat"])
            sat_rgb = cv2.cvtColor(cv2.imread(sat_path), cv2.COLOR_BGR2RGB)
            ax_s.imshow(sat_rgb)
            add_colored_border(ax_s, is_correct=is_right, linewidth=4.0)

            tag = "✓ GT" if is_right else "✗"
            title_color = "#15803d" if is_right else "#b91c1c"
            prefix = "70° Model | " if k == 0 else ""
            ax_s.set_title(
                f"{prefix}Top-{k + 1} ({tag})\nSim: {sim_score:.4f}",
                fontsize=9,
                fontweight="bold",
                color=title_color,
                pad=3,
            )

    fig.suptitle(
        f"Top-5 Satellite Retrieval on 70° FoV Queries (Unknown Heading): Teacher (360° Aligned) vs. 70° FoV Model {title_suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    png_path = f"{out_path_prefix}.png"
    pdf_path = f"{out_path_prefix}.pdf"
    plt.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_path} and {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize Top-5 Satellite Matches on 70-FoV Queries")
    parser.add_argument("--data_folder", default="/content/dataset/cvusa", type=str)
    parser.add_argument(
        "--teacher_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage1/teacher/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--student_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage1/70_tuned_lr3e5/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage1/visualizations_70fov",
        type=str,
    )
    parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", type=str)
    parser.add_argument("--img_size", default=378, type=int)
    parser.add_argument("--num_samples", default=5, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("1. Loading Teacher and 70-FoV Student Models...")
    teacher_model = load_stage1_model(args.model, args.img_size, args.teacher_ckpt, device)
    student_model = load_stage1_model(args.model, args.img_size, args.student_ckpt, device)

    data_config = student_model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    sat_size = (args.img_size, args.img_size)
    grd_size = (140, 756)
    sat_transform, grd_transform = get_transforms_val(sat_size, grd_size, mean=mean, std=std)

    ref_dataset = CVUSADatasetEval(
        data_folder=args.data_folder,
        split="val",
        img_type="reference",
        transforms=sat_transform,
    )
    ref_loader = DataLoader(
        ref_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print("\n2. Extracting Satellite Reference Gallery Features for Teacher...")
    tea_sat_feats, sat_labels = extract_gallery_features(teacher_model, ref_loader, device)

    print("\n3. Extracting Satellite Reference Gallery Features for 70-FoV Student...")
    stu_sat_feats, _ = extract_gallery_features(student_model, ref_loader, device)

    df_val = ref_dataset.df.reset_index(drop=True)
    num_val = len(df_val)

    rng = np.random.RandomState(args.seed)
    candidate_indices = rng.permutation(num_val)

    pure_random_records = []
    showcase_records = []

    print("\n4. Evaluating 70-FoV Random Queries...")
    for val_idx in candidate_indices:
        if len(pure_random_records) >= args.num_samples and len(showcase_records) >= args.num_samples:
            break

        grd_rel_path = df_val.loc[val_idx, "ground"]
        gt_label = int(df_val.loc[val_idx, "idx"])
        grd_path = os.path.join(args.data_folder, grd_rel_path)
        raw_bgr = cv2.imread(grd_path)
        if raw_bgr is None:
            continue
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

        shift_frac = float(rng.uniform(0.0, 1.0))
        query_tiled, pano_vis, crop_vis, start_col, grd_width = prepare_70fov_query_tensor(
            raw_rgb, grd_transform, shift_frac, fov_deg=70
        )

        with torch.no_grad(), autocast():
            q_tensor = query_tiled.unsqueeze(0).to(device)
            tea_q = F.normalize(teacher_model(q_tensor, mode=True), dim=-1).cpu().to(torch.float32)
            stu_q = F.normalize(student_model(q_tensor, mode=True), dim=-1).cpu().to(torch.float32)

        tea_sims = (tea_q @ tea_sat_feats.T).squeeze(0)
        stu_sims = (stu_q @ stu_sat_feats.T).squeeze(0)

        tea_top5_scores, tea_top5_idx = torch.topk(tea_sims, k=5, largest=True, sorted=True)
        stu_top5_scores, stu_top5_idx = torch.topk(stu_sims, k=5, largest=True, sorted=True)

        tea_top5_labels = sat_labels[tea_top5_idx].tolist()
        stu_top5_labels = sat_labels[stu_top5_idx].tolist()

        record = {
            "val_idx": int(val_idx),
            "gt_label": gt_label,
            "shift_deg": shift_frac * 360.0,
            "pano_vis": pano_vis,
            "crop_vis": crop_vis,
            "tea_top5_indices": tea_top5_idx.tolist(),
            "tea_top5_scores": tea_top5_scores.tolist(),
            "tea_top5_labels": tea_top5_labels,
            "stu_top5_indices": stu_top5_idx.tolist(),
            "stu_top5_scores": stu_top5_scores.tolist(),
            "stu_top5_labels": stu_top5_labels,
        }

        if len(pure_random_records) < args.num_samples:
            pure_random_records.append(record)

        # Showcase: 70-FoV model gets Top-1 right while Teacher misses Top-1 on the 70-FoV crop
        if len(showcase_records) < args.num_samples:
            if stu_top5_labels[0] == gt_label and tea_top5_labels[0] != gt_label:
                showcase_records.append(record)

    render_comparison_figure(
        pure_random_records,
        df_val,
        args.data_folder,
        out_path_prefix=os.path.join(args.out_dir, "qualitative_70fov_random5"),
        title_suffix="(5 Random Test Queries)",
    )

    if len(showcase_records) == args.num_samples:
        render_comparison_figure(
            showcase_records,
            df_val,
            args.data_folder,
            out_path_prefix=os.path.join(args.out_dir, "qualitative_70fov_showcase5"),
            title_suffix="(5 Random Queries Where 70° Model Recovers Top-1)",
        )


if __name__ == "__main__":
    main()
