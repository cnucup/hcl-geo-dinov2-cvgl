"""
Quick evaluation + artifact-token diagnostic for Stage II (or Stage I) CLS || GeM models.

1. Evaluates 3 descriptors separately at 70° and 360° (plus 180°, 90° optional) on CVUSA val (8,884):
     - CLS part only (first D dims, L2-normalized)
     - GeM part only (last D dims, L2-normalized)
     - CLS || GeM (full 2D vector, L2-normalized)
   Supports both standard CVUSADatasetEval protocol and --random_heading (seeded circular shifts),
   plus paired two-sided exact McNemar tests.

2. Inspects DINOv2 patch-token L2 norms (both pre-LayerNorm after Block 11 and post-LayerNorm)
   across N validation ground (70° & 360°) and satellite images to check for 10x artifact outlier tokens.
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def exact_mcnemar_p(hits_a, hits_b):
    a_only = int(np.sum(hits_a & ~hits_b))
    b_only = int(np.sum(~hits_a & hits_b))
    n = a_only + b_only
    if n == 0:
        return 1.0, a_only, b_only
    k = min(a_only, b_only)
    log_half_n = n * math.log(0.5)
    lg_n1 = math.lgamma(n + 1)
    tail = sum(math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n) for i in range(k + 1))
    return min(1.0, 2.0 * tail), a_only, b_only


class SeededQueryDataset(Dataset):
    def __init__(self, data_folder, fov, transform, shift_fracs=None):
        self.data_folder = data_folder
        self.fov = fov
        self.transform = transform
        self.shift_fracs = shift_fracs
        df = pd.read_csv(f"{data_folder}/splits/val-19zl.csv", header=None)
        df = df.rename(columns={0: "sat", 1: "ground", 2: "ground_anno"})
        df["idx"] = df.sat.map(lambda x: int(x.split("/")[-1].split(".")[0]))
        self.images = df.ground.values
        self.labels = df.idx.values

    def __getitem__(self, index):
        bgr = cv2.imread(f"{self.data_folder}/{self.images[index]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self.transform(image=rgb)["image"]
        w = img.shape[-1]
        grd_w = int(self.fov / 360.0 * w)
        if self.shift_fracs is not None:
            shift_px = int(float(self.shift_fracs[index]) * w)
            j = torch.arange(0, w)
            crop = img[:, :, ((j - shift_px) % w)[:grd_w]]
        else:
            crop = img[:, :, :grd_w]

        if self.fov == 180:
            crop = crop.repeat(1, 1, 2)
        elif self.fov == 270:
            crop = crop.repeat(1, 1, 2)[:, :, :w]
        elif self.fov == 90:
            crop = crop.repeat(1, 1, 4)
        elif self.fov == 70:
            crop = crop.repeat(1, 1, 6)[:, :, :w]
        return crop, torch.tensor(self.labels[index], dtype=torch.long)

    def __len__(self):
        return len(self.images)


@torch.no_grad()
def extract_raw(model, loader, device, mode):
    feats, labels = [], []
    for img, ids in loader:
        img = img.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            f = model(img, mode=mode)
        feats.append(f.float().cpu())
        labels.append(ids.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def eval_descriptor(qf_raw, gf_raw, q_labels, ref2index, slc, device):
    q = F.normalize(qf_raw[:, slc].to(device), dim=-1)
    g = F.normalize(gf_raw[:, slc].to(device), dim=-1)
    sims = q @ g.T
    gt_idx = torch.tensor([ref2index[int(x)] for x in q_labels.tolist()], device=device)
    gt_sim = sims[torch.arange(len(q_labels), device=device), gt_idx].unsqueeze(1)
    ranks = (sims > gt_sim).sum(dim=1)
    n = len(q_labels)
    res = {
        "R@1": float((ranks < 1).float().mean().item() * 100.0),
        "R@5": float((ranks < 5).float().mean().item() * 100.0),
        "R@10": float((ranks < 10).float().mean().item() * 100.0),
        "R@1%": float((ranks < (n // 100)).float().mean().item() * 100.0),
    }
    return res, (ranks < 1).cpu().numpy()


@torch.no_grad()
def inspect_patch_norms(model, stage, loader, device, is_query=True, expert_key="70", max_samples=256):
    pre_norms, post_norms, cls_pre_norms, cls_post_norms = [], [], [], []
    prefix = getattr(model.model, "num_prefix_tokens", 1) if hasattr(model, "model") else 1
    seen = 0
    for img, _ in loader:
        if seen >= max_samples:
            break
        take = min(len(img), max_samples - seen)
        img = img[:take].to(device, non_blocking=True)
        seen += take

        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            if stage == "review":
                x = model._shared_forward(img)
                exp = getattr(model, f"last_expert_{expert_key}")
                for blk in exp.blocks:
                    x = blk(x)
                pre_x = x.float()
                post_x = exp.norm(x).float()
            else:
                x = model.model.patch_embed(img)
                x = model.model._pos_embed(x)
                x = model.model.patch_drop(x)
                x = model.model.norm_pre(x)
                for blk in model.model.blocks:
                    x = blk(x)
                pre_x = x.float()
                post_x = model.model.norm(x).float()

        pre_p = pre_x[:, prefix:, :].norm(dim=-1)   # (B, N_p)
        post_p = post_x[:, prefix:, :].norm(dim=-1)
        pre_norms.append(pre_p.cpu())
        post_norms.append(post_p.cpu())
        cls_pre_norms.append(pre_x[:, 0].norm(dim=-1).cpu())
        cls_post_norms.append(post_x[:, 0].norm(dim=-1).cpu())

    def summarize(mat, cls_vec, tag):
        # mat: (N, N_p)
        med_per_img = mat.median(dim=1).values
        max_per_img = mat.max(dim=1).values
        ratios = max_per_img / med_per_img.clamp(min=1e-6)
        gt5 = float((ratios > 5.0).float().mean().item() * 100.0)
        gt10 = float((ratios > 10.0).float().mean().item() * 100.0)
        tok_ratios = mat / med_per_img.unsqueeze(1).clamp(min=1e-6)
        frac_tok_gt5 = float((tok_ratios > 5.0).float().mean().item() * 100.0)
        frac_tok_gt10 = float((tok_ratios > 10.0).float().mean().item() * 100.0)
        print(
            f"  [{tag:14s}] CLS={cls_vec.mean():.1f} | Patch med={mat.median():.1f}, mean={mat.mean():.1f}, "
            f"p95={torch.quantile(mat.flatten(), 0.95):.1f}, p99={torch.quantile(mat.flatten(), 0.99):.1f}, max={mat.max():.1f} | "
            f"Img max/med p50={ratios.median():.2f}x, max={ratios.max():.2f}x | "
            f"Imgs(>5x={gt5:.1f}%, >10x={gt10:.1f}%) | Toks(>5x={frac_tok_gt5:.2f}%, >10x={frac_tok_gt10:.2f}%)"
        )

    pre_mat = torch.cat(pre_norms, dim=0)
    post_mat = torch.cat(post_norms, dim=0)
    summarize(pre_mat, torch.cat(cls_pre_norms, dim=0), "Pre-LayerNorm")
    summarize(post_mat, torch.cat(cls_post_norms, dim=0), "Post-LayerNorm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_dir", default="/content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned", type=str)
    parser.add_argument("--data_folder", default="/content/dataset/cvusa", type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--stage", default="review", choices=["review", "stage1"])
    parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", type=str)
    parser.add_argument("--img_size", default=378, type=int)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", default=16, type=int)
    parser.add_argument("--lora_alpha", default=32.0, type=float)
    parser.add_argument("--pool_mode", default="cls_gem", choices=["cls_gem", "cls_mean"])
    parser.add_argument("--fovs", nargs="+", type=int, default=[360, 70])
    parser.add_argument("--random_heading", action="store_true", help="Apply seeded random heading shifts below 360° too")
    parser.add_argument("--baseline_ckpt", default="", type=str, help="Optional baseline CLS-only ckpt for McNemar")
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    from HCL_Geo.dataset.cvusa_fov_360_180_70 import CVUSADatasetEval
    from HCL_Geo.transforms import get_transforms_val
    from HCL_Geo.utils import setup_system
    from HCL_Geo.model_review_agg import TimmModel_Review_Share_Agg
    from HCL_Geo.model_contin_agg import TimmModel_Contin_Share_Agg
    from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share

    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.stage == "review":
        model = TimmModel_Review_Share_Agg(
            args.model, pretrained=False, img_size=args.img_size, continue_learn=None,
            num_expert_blocks=1, use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
            pool_mode=args.pool_mode, gem_p_init=1.5, proj_dim=0,
        )
    else:
        model = TimmModel_Contin_Share_Agg(
            args.model, pretrained=False, img_size=args.img_size, continue_learn=args.checkpoint,
            use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
            pool_mode=args.pool_mode, gem_p_init=1.5, proj_dim=0,
        )

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()
    gem_str = f"{model.aggregator.gem_p.item():.4f}" if model.aggregator.gem_p is not None else "N/A"
    print(f"[Loaded {args.stage}] {args.checkpoint} | missing={len(missing)}, unexpected={len(unexpected)} | learned gem_p={gem_str}")

    base_model, base_gf, base_ref2idx = None, None, None
    if args.baseline_ckpt:
        base_model = TimmModel_Contin_Share(
            args.model, pretrained=False, img_size=args.img_size, continue_learn=args.baseline_ckpt, use_lora=False
        )
        bsd = torch.load(args.baseline_ckpt, map_location="cpu", weights_only=False)
        if isinstance(bsd, dict) and "model_state_dict" in bsd:
            bsd = bsd["model_state_dict"]
        base_model.load_state_dict(bsd, strict=False)
        base_model = base_model.to(device).eval()
        print(f"[Loaded Baseline CLS] {args.baseline_ckpt}")

    cfg = model.get_config()
    sat_t, grd_t = get_transforms_val((args.img_size, args.img_size), (140, 756), mean=cfg["mean"], std=cfg["std"])
    ref_ds = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="reference", transforms=sat_t)
    ref_loader = DataLoader(ref_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    gf_raw, sat_labels = extract_raw(model, ref_loader, device, mode=False)
    ref2index = {int(lbl): idx for idx, lbl in enumerate(sat_labels.tolist())}
    if base_model is not None:
        base_gf, _ = extract_raw(base_model, ref_loader, device, mode=False)
        base_ref2idx = ref2index

    rng = np.random.RandomState(args.seed)
    shared_shifts = rng.uniform(0.0, 1.0, size=len(sat_labels))

    print("\n" + "=" * 88)
    print(f"Half-Descriptor Check (seed={args.seed}, random_heading_below_360={args.random_heading})")
    print("=" * 88)

    d = model.embed_dim
    q_loaders_for_norm = {}
    for fov in args.fovs:
        use_shift = (fov == 360) or args.random_heading
        q_ds = SeededQueryDataset(args.data_folder, fov, grd_t, shift_fracs=shared_shifts if use_shift else None)
        q_loader = DataLoader(q_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        q_loaders_for_norm[fov] = q_loader
        qf_raw, q_lbl = extract_raw(model, q_loader, device, mode=True)

        m_cls, h_cls = eval_descriptor(qf_raw, gf_raw, q_lbl, ref2index, slice(0, d), device)
        m_gem, h_gem = eval_descriptor(qf_raw, gf_raw, q_lbl, ref2index, slice(d, 2 * d), device)
        m_cat, h_cat = eval_descriptor(qf_raw, gf_raw, q_lbl, ref2index, slice(0, 2 * d), device)
        p_cat_cls, a1, b1 = exact_mcnemar_p(h_cat, h_cls)
        p_gem_cls, a2, b2 = exact_mcnemar_p(h_gem, h_cls)

        print(f"\n--- FoV = {fov}° ---")
        print(f"  CLS only   (first {d}) : R@1={m_cls['R@1']:.2f}% | R@5={m_cls['R@5']:.2f}% | R@10={m_cls['R@10']:.2f}% | R@1%={m_cls['R@1%']:.2f}%")
        print(f"  GeM only   (last  {d}) : R@1={m_gem['R@1']:.2f}% | R@5={m_gem['R@5']:.2f}% | R@10={m_gem['R@10']:.2f}% | R@1%={m_gem['R@1%']:.2f}%  (vs CLS: p={p_gem_cls:.2e}, {a2}/{b2})")
        print(f"  CLS || GeM (full {2*d}) : R@1={m_cat['R@1']:.2f}% | R@5={m_cat['R@5']:.2f}% | R@10={m_cat['R@10']:.2f}% | R@1%={m_cat['R@1%']:.2f}%  (vs CLS: Δ={m_cat['R@1']-m_cls['R@1']:+.2f}%, p={p_cat_cls:.2e}, {a1}/{b1})")
        if base_model is not None:
            bqf, _ = extract_raw(base_model, q_loader, device, mode=True)
            m_base, h_base = eval_descriptor(bqf, base_gf, q_lbl, base_ref2idx, slice(0, d), device)
            p_base, ab, bb = exact_mcnemar_p(h_cat, h_base)
            print(f"  Baseline   (CLS ckpt)  : R@1={m_base['R@1']:.2f}% | R@5={m_base['R@5']:.2f}% | R@10={m_base['R@10']:.2f}% | R@1%={m_base['R@1%']:.2f}%  (Agg vs Base: Δ={m_cat['R@1']-m_base['R@1']:+.2f}%, p={p_base:.2e}, {ab}/{bb})")

    print("\n" + "=" * 88)
    print("Patch-Token Norm Outlier Check (N=256 val images; checking 10x artifact tokens)")
    print("=" * 88)
    inspect_patch_norms(model, args.stage, ref_loader, device, is_query=False, expert_key="70", max_samples=256)
    for fov in args.fovs:
        ekey = "360" if fov == 360 else ("180" if fov == 180 else "70")
        print(f"Ground FoV = {fov}° (expert={ekey}):")
        inspect_patch_norms(model, args.stage, q_loaders_for_norm[fov], device, is_query=True, expert_key=ekey, max_samples=256)


if __name__ == "__main__":
    main()
