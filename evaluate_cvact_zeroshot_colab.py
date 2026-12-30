"""
Zero-shot cross-dataset evaluation on CVACT val (ANU_data_small + ACT_data.mat)
for CVUSA-trained ConvNeXt-B (Stage II) vs. DINOv2 (Stage II Full FT & LoRA).

Reads ACT_data.mat (`panoIds` and 1-based `valSet['all_inds']`), auto-resolves
`satview_polish` / `streetview` directories and file extensions (.jpg/.png), and
evaluates all models on identical seeded random headings (seed=42) with paired
exact McNemar tests and 10,000-sample bootstrap 95% CIs.
"""

import argparse
import glob
import math
import os
import sys

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ALL_FOV_SPECS = [
    ("360_know", 360, False),
    ("360", 360, True),
    ("270", 270, True),
    ("180", 180, True),
    ("90", 90, True),
    ("70", 70, True),
]


def _unwrap_mat_str(val):
    while isinstance(val, (np.ndarray, list, tuple)):
        if len(val) == 0:
            return ""
        val = val[0]
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    return str(val).strip()


def resolve_cvact_paths(data_folder, mat_path_arg=""):
    """Locate ACT_data.mat plus satview_polish and streetview image directories."""
    mat_candidates = []
    if mat_path_arg:
        mat_candidates.append(mat_path_arg)
    mat_candidates.extend([
        os.path.join(data_folder, "ACT_data.mat"),
        os.path.join(data_folder, "ANU_data_small", "ACT_data.mat"),
    ])
    mat_candidates.extend(sorted(glob.glob(os.path.join(data_folder, "**", "ACT_data.mat"), recursive=True)))
    mat_path = next((p for p in mat_candidates if p and os.path.isfile(p)), None)
    if mat_path is None:
        raise FileNotFoundError(f"Could not find ACT_data.mat under {data_folder}. Pass --mat_path explicitly.")

    root_candidates = [
        os.path.join(data_folder, "ANU_data_small"),
        data_folder,
        os.path.dirname(mat_path),
    ]
    sat_dir, grd_dir = None, None
    for root in root_candidates:
        s_cand = os.path.join(root, "satview_polish")
        g_cand = os.path.join(root, "streetview")
        if os.path.isdir(s_cand) and os.path.isdir(g_cand):
            sat_dir, grd_dir = s_cand, g_cand
            break
    if sat_dir is None or grd_dir is None:
        raise FileNotFoundError(
            f"Could not find satview_polish/ and streetview/ under {data_folder} or {data_folder}/ANU_data_small."
        )
    return mat_path, sat_dir, grd_dir


def _extract_val_indices(mat):
    """Extract raw val index array from ACT_data.mat across common schema variants."""
    for top_key in ("valSet", "valSetAll"):
        if top_key not in mat:
            continue
        node = mat[top_key]
        names = getattr(node.dtype, "names", None) or ()
        for field in ("valInd", "all_inds", "allDataIdx"):
            if field in names:
                arr = np.asarray(node[field][0][0]).reshape(-1)
                return [int(x) for x in arr], f"{top_key}.{field}"
    raise KeyError("Could not locate valInd / all_inds / allDataIdx in ACT_data.mat")


def load_cvact_val_pairs(data_folder, mat_path_arg=""):
    """Load CVACT validation (pos, pano_id, sat_path, grd_path) tuples from ACT_data.mat."""
    mat_path, sat_dir, grd_dir = resolve_cvact_paths(data_folder, mat_path_arg)
    mat = sio.loadmat(mat_path)

    raw_pano_ids = np.asarray(mat["panoIds"]).reshape(-1)
    pano_ids = [_unwrap_mat_str(x) for x in raw_pano_ids]
    val_raw, split_src = _extract_val_indices(mat)
    if not val_raw:
        raise RuntimeError(f"No validation indices found in {mat_path}")

    def _find_ext(directory, pid, suffix):
        return next((ext for ext in (".jpg", ".png", ".jpeg") if os.path.isfile(os.path.join(directory, f"{pid}{suffix}{ext}"))), None)

    # Detect 1-based MATLAB indexing vs 0-based Python indexing by checking actual files on disk
    offset = 1 if min(val_raw) >= 1 else 0
    if offset == 1:
        pid_1b = pano_ids[val_raw[0] - 1]
        pid_0b = pano_ids[val_raw[0]]
        has_1b = _find_ext(sat_dir, pid_1b, "_satView_polish") and _find_ext(grd_dir, pid_1b, "_grdView")
        has_0b = _find_ext(sat_dir, pid_0b, "_satView_polish") and _find_ext(grd_dir, pid_0b, "_grdView")
        if not has_1b and has_0b:
            offset = 0
    val_indices = [i - offset for i in val_raw]

    sat_ext, grd_ext = None, None
    for idx in val_indices[:25]:
        pid = pano_ids[idx]
        sat_ext = sat_ext or _find_ext(sat_dir, pid, "_satView_polish")
        grd_ext = grd_ext or _find_ext(grd_dir, pid, "_grdView")
        if sat_ext and grd_ext:
            break
    if sat_ext is None or grd_ext is None:
        raise FileNotFoundError(
            f"Sample files for panoId '{pano_ids[val_indices[0]]}' not found in {sat_dir} / {grd_dir}."
        )

    pairs, skipped = [], 0
    for mat_idx in val_indices:
        pid = pano_ids[mat_idx]
        sat_p = os.path.join(sat_dir, f"{pid}_satView_polish{sat_ext}")
        grd_p = os.path.join(grd_dir, f"{pid}_grdView{grd_ext}")
        if os.path.isfile(sat_p) and os.path.isfile(grd_p):
            pairs.append((len(pairs), pid, sat_p, grd_p))
        else:
            skipped += 1

    print(f"[CVACT Val] mat={mat_path} ({split_src}, offset={offset}) | samples={len(pairs)} | skipped_missing={skipped}")
    return pairs


class CVACTSatDataset(Dataset):
    def __init__(self, pairs, dino_transform, conv_transform=None):
        self.pairs = pairs
        self.dino_transform = dino_transform
        self.conv_transform = conv_transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        idx, _, sat_p, _ = self.pairs[index]
        bgr = cv2.imread(sat_p)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read satellite image: {sat_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_dino = self.dino_transform(image=rgb)["image"]
        if self.conv_transform is not None:
            t_conv = self.conv_transform(image=rgb)["image"]
            return t_dino, t_conv, torch.tensor(idx, dtype=torch.long)
        return t_dino, torch.tensor(idx, dtype=torch.long)


class CVACTQueryDataset(Dataset):
    def __init__(self, pairs, fov, shift_fracs, apply_shift, dino_transform, conv_transform=None):
        self.pairs = pairs
        self.fov = fov
        self.shift_fracs = shift_fracs
        self.apply_shift = apply_shift
        self.dino_transform = dino_transform
        self.conv_transform = conv_transform

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _crop_and_repeat(tensor_img, fov, shift_frac, apply_shift):
        w = tensor_img.shape[-1]
        grd_w = int(fov / 360.0 * w)
        if apply_shift:
            shift_px = int(float(shift_frac) * w)
            j = torch.arange(0, w)
            crop = tensor_img[:, :, ((j - shift_px) % w)[:grd_w]]
        else:
            crop = tensor_img[:, :, :grd_w]

        if fov == 180:
            return crop.repeat(1, 1, 2)
        if fov == 270:
            return crop.repeat(1, 1, 2)[:, :, :w]
        if fov == 90:
            return crop.repeat(1, 1, 4)
        if fov == 70:
            return crop.repeat(1, 1, 6)[:, :, :w]
        return crop

    def __getitem__(self, index):
        idx, _, _, grd_p = self.pairs[index]
        bgr = cv2.imread(grd_p)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read ground image: {grd_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s = self.shift_fracs[index]
        q_dino = self._crop_and_repeat(self.dino_transform(image=rgb)["image"], self.fov, s, self.apply_shift)
        if self.conv_transform is not None:
            q_conv = self._crop_and_repeat(self.conv_transform(image=rgb)["image"], self.fov, s, self.apply_shift)
            return q_dino, q_conv, torch.tensor(idx, dtype=torch.long)
        return q_dino, torch.tensor(idx, dtype=torch.long)


def load_model(ckpt_path, model_name, img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]

    is_stage2 = any(k.startswith("last_expert_70") or k.startswith("classifier.") for k in sd.keys())
    use_lora = any("lora_A" in k for k in sd.keys())
    lora_r = 16
    if use_lora:
        for k, v in sd.items():
            if "lora_A" in k:
                lora_r = int(v.shape[0])
                break

    if is_stage2:
        model = TimmModel_Review_Share(
            model_name,
            pretrained=False,
            img_size=img_size,
            continue_learn=None,
            num_expert_blocks=1,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=float(lora_r * 2),
        )
    else:
        model = TimmModel_Contin_Share(
            model_name,
            pretrained=False,
            img_size=img_size,
            continue_learn=None,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=float(lora_r * 2),
        )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[Loaded] {model_name} <- {ckpt_path} | missing={len(missing)}, unexpected={len(unexpected)}")
    return model.to(device).eval()


@torch.no_grad()
def extract_features(model, loader, device, input_slot, mode):
    feats, labels = [], []
    for batch in loader:
        img = batch[input_slot].to(device, non_blocking=True)
        ids = batch[-1]
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            f = F.normalize(model(img, mode=mode), dim=-1)
        feats.append(f.float().cpu())
        labels.append(ids.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def compute_metrics_and_hits(qf, gf, q_labels, ref2index, device):
    qf_g = qf.to(device)
    gf_g = gf.to(device)
    gt_idx = torch.tensor([ref2index[int(x)] for x in q_labels.tolist()], device=device)

    ranks_all = []
    for i in range(0, len(qf_g), 512):
        sims = qf_g[i : i + 512] @ gf_g.T
        gt_s = sims[torch.arange(len(sims), device=device), gt_idx[i : i + 512]].unsqueeze(1)
        ranks_all.append((sims > gt_s).sum(dim=1).cpu())
    ranks = torch.cat(ranks_all, dim=0)
    n = len(q_labels)
    top1_k = max(1, n // 100)
    metrics = {
        "R@1": float((ranks < 1).float().mean().item() * 100.0),
        "R@5": float((ranks < 5).float().mean().item() * 100.0),
        "R@10": float((ranks < 10).float().mean().item() * 100.0),
        "R@1%": float((ranks < top1_k).float().mean().item() * 100.0),
    }
    return metrics, (ranks < 1).numpy()


def paired_stats(h_a, h_b, n_boot=10000, seed=42):
    """Exact two-sided McNemar test + paired bootstrap 95% CI for (B - A)."""
    b_only = int(np.sum((~h_a) & h_b))
    a_only = int(np.sum(h_a & (~h_b)))
    n_disc = b_only + a_only
    if n_disc == 0:
        p = 1.0
    else:
        k = min(b_only, a_only)
        lh = n_disc * math.log(0.5)
        lgn = math.lgamma(n_disc + 1)
        p = min(1.0, 2.0 * sum(math.exp(lgn - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + lh) for i in range(k + 1)))

    rng = np.random.default_rng(seed)
    diff = h_b.astype(np.float64) - h_a.astype(np.float64)
    n = len(diff)
    boots = np.array([100.0 * diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100.0 * diff.mean(), b_only, a_only, p, lo, hi


def main():
    parser = argparse.ArgumentParser(description="Zero-shot CVUSA -> CVACT validation evaluation")
    parser.add_argument("--repo_dir", default="/content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned", type=str)
    parser.add_argument("--data_folder", default="/content/dataset/cvact", type=str)
    parser.add_argument("--mat_path", default="", type=str)
    parser.add_argument("--ground_cutting", default=0, type=int, help="Optional top/bottom crop pixels before resize (0=default)")
    parser.add_argument(
        "--convnext_ckpt",
        default="/content/drive/MyDrive/CVGL/cvusa_paper_revised/review/best_model.pth",
        type=str,
        help="Optional ConvNeXt-B Stage II checkpoint (pass '' to skip ConvNeXt)",
    )
    parser.add_argument(
        "--fullft_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage2_review_from_llrd_fullft/review/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--lora_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage2_review_from_llrd_lora/review/best_model.pth",
        type=str,
    )
    parser.add_argument(
        "--stage1_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage1_llrd/70/weights_end.pth",
        type=str,
    )
    parser.add_argument("--include_stage1", action="store_true", help="Also evaluate DINOv2 Stage I LLRD T4")
    parser.add_argument("--dinov2_model", default="vit_base_patch14_dinov2.lvd142m", type=str)
    parser.add_argument("--dinov2_img_size", default=378, type=int)
    parser.add_argument("--convnext_model", default="convnext_base.fb_in22k_ft_in1k_384", type=str)
    parser.add_argument("--convnext_img_size", default=384, type=int)
    parser.add_argument("--fovs", nargs="+", default=["360_know", "360", "270", "180", "90", "70"])
    parser.add_argument("--protocol", default="random", choices=["random", "standard"])
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    from HCL_Geo.transforms import get_transforms_val
    from HCL_Geo.utils import setup_system
    from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share, TimmModel_Review_Share

    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pairs = load_cvact_val_pairs(args.data_folder, args.mat_path)
    spec_map = {name: (fov, rand_below) for name, fov, rand_below in ALL_FOV_SPECS}
    fov_specs = [(name, *spec_map[name]) for name in args.fovs]

    model_specs = []
    if args.include_stage1 and args.stage1_ckpt and os.path.exists(args.stage1_ckpt):
        model_specs.append(("DINOv2 Stage I", args.stage1_ckpt, args.dinov2_model, args.dinov2_img_size, 0))
    if args.fullft_ckpt and os.path.exists(args.fullft_ckpt):
        model_specs.append(("DINOv2 Full FT", args.fullft_ckpt, args.dinov2_model, args.dinov2_img_size, 0))
    if args.lora_ckpt and os.path.exists(args.lora_ckpt):
        model_specs.append(("DINOv2 LoRA", args.lora_ckpt, args.dinov2_model, args.dinov2_img_size, 0))
    use_conv = bool(args.convnext_ckpt and os.path.exists(args.convnext_ckpt))
    if use_conv:
        model_specs.append(("ConvNeXt-B", args.convnext_ckpt, args.convnext_model, args.convnext_img_size, 1))
    elif args.convnext_ckpt:
        print(f"[Warn] ConvNeXt checkpoint not found at {args.convnext_ckpt}; skipping ConvNeXt-B.")

    if not model_specs:
        raise RuntimeError("No valid checkpoints found to evaluate.")

    dino_mean, dino_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    conv_mean, conv_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    sat_tf_d, grd_tf_d = get_transforms_val(
        (args.dinov2_img_size, args.dinov2_img_size), (140, 756), mean=dino_mean, std=dino_std, ground_cutting=args.ground_cutting
    )
    sat_tf_c, grd_tf_c = (None, None)
    if use_conv:
        sat_tf_c, grd_tf_c = get_transforms_val(
            (args.convnext_img_size, args.convnext_img_size), (140, 768), mean=conv_mean, std=conv_std, ground_cutting=args.ground_cutting
        )

    sat_ds = CVACTSatDataset(pairs, sat_tf_d, sat_tf_c)
    sat_loader = DataLoader(sat_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    loaded_models = {}
    gallery_feats = {}
    ref2index = None
    for label, ckpt, mname, imsize, slot in model_specs:
        m = load_model(ckpt, mname, imsize, device, TimmModel_Contin_Share, TimmModel_Review_Share)
        gf, sat_ids = extract_features(m, sat_loader, device, slot, mode=False)
        loaded_models[label] = (m, slot)
        gallery_feats[label] = gf
        if ref2index is None:
            ref2index = {int(x): idx for idx, x in enumerate(sat_ids.tolist())}

    rng = np.random.RandomState(args.seed)
    shared_shifts = rng.uniform(0.0, 1.0, size=len(pairs))

    results = {label: {} for label, _, _, _, _ in model_specs}
    hits = {label: {} for label, _, _, _, _ in model_specs}

    print("\n" + "=" * 96)
    print(f"Zero-Shot CVUSA -> CVACT Val Evaluation | N={len(pairs)} | protocol={args.protocol} | seed={args.seed} | cut={args.ground_cutting}")
    print("=" * 96)

    for fov_name, fov, is_unknown in fov_specs:
        apply_shift = is_unknown if args.protocol == "random" else (fov_name == "360")
        q_ds = CVACTQueryDataset(pairs, fov, shared_shifts, apply_shift, grd_tf_d, grd_tf_c)
        q_loader = DataLoader(q_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        print(f"\n--- CVACT FoV = {fov_name} (shift={apply_shift}) ---")
        for label, _, _, _, slot in model_specs:
            m, _ = loaded_models[label]
            qf, q_ids = extract_features(m, q_loader, device, slot, mode=True)
            met, h = compute_metrics_and_hits(qf, gallery_feats[label], q_ids, ref2index, device)
            results[label][fov_name] = met
            hits[label][fov_name] = h
            print(f"  {label:<16} | R@1={met['R@1']:6.2f}% | R@5={met['R@5']:6.2f}% | R@10={met['R@10']:6.2f}% | R@1%={met['R@1%']:6.2f}%")

    print("\n--- Clean Summary Table (CVACT Zero-Shot R@1 / R@5 / R@10) ---")
    hdr = "| Model | " + " | ".join(f"{f}" for f, _, _ in fov_specs) + " | Avg R@1 |"
    sep = "| :--- | " + " | ".join(":---:" for _ in fov_specs) + " | :---: |"
    print(hdr)
    print(sep)
    for label, _, _, _, _ in model_specs:
        cells = [f"{results[label][f]['R@1']:.2f} / {results[label][f]['R@5']:.2f} / {results[label][f]['R@10']:.2f}" for f, _, _ in fov_specs]
        avg_r1 = float(np.mean([results[label][f]["R@1"] for f, _, _ in fov_specs]))
        print(f"| {label} | " + " | ".join(cells) + f" | **{avg_r1:.2f}%** |")

    if "DINOv2 Full FT" in hits and "DINOv2 LoRA" in hits:
        print("\n--- Paired McNemar: DINOv2 LoRA vs. DINOv2 Full FT (CVACT Zero-Shot) ---")
        for f, _, _ in fov_specs:
            d, b_o, a_o, p, lo, hi = paired_stats(hits["DINOv2 Full FT"][f], hits["DINOv2 LoRA"][f], seed=args.seed)
            print(f"  {f:<9} | Delta={d:+6.2f}% | LoRA+/FullFT-={b_o}/{a_o} | p={p:.2e} | 95% CI=[{lo:+.2f}%, {hi:+.2f}%]")

    if "ConvNeXt-B" in hits and "DINOv2 LoRA" in hits:
        print("\n--- Paired McNemar: DINOv2 LoRA vs. ConvNeXt-B (CVACT Zero-Shot) ---")
        for f, _, _ in fov_specs:
            d, b_o, a_o, p, lo, hi = paired_stats(hits["ConvNeXt-B"][f], hits["DINOv2 LoRA"][f], seed=args.seed)
            print(f"  {f:<9} | Delta={d:+6.2f}% | LoRA+/Conv-={b_o}/{a_o} | p={p:.2e} | 95% CI=[{lo:+.2f}%, {hi:+.2f}%]")

    std_4 = [f for f in ("360", "180", "90", "70") if f in spec_map and f in args.fovs]
    if std_4:
        print("\n--- Ready-to-Paste LaTeX Rows (CVACT Zero-Shot R@1 / R@5 / R@10 @ " + ", ".join(std_4) + ") ---")
        for label, _, _, _, _ in model_specs:
            vals = " & ".join(
                f"{results[label][f]['R@1']:.1f} & {results[label][f]['R@5']:.1f} & {results[label][f]['R@10']:.1f}"
                for f in std_4
            )
            print(f"{label:<16} & {vals} \\\\")


if __name__ == "__main__":
    main()
