"""
Evaluate a 50/50 score-level ensemble of DINOv2 (e.g. S8 LoRA) and ConvNeXt-B
on CVUSA across all 6 evaluation settings (360_know, 360°, 270°, 180°, 90°, 70°).

For every query, computes L2-normalized cosine similarity matrices from both models
over the full 8,884-tile satellite gallery, averages them:
    sim_ensemble = (sim_dinov2 + sim_convnext) / 2.0
and re-ranks the gallery to report R@1, R@5, R@10, and R@1% plus paired McNemar tests.

Outputs both Markdown/console tables and ready-to-paste LaTeX rows.
"""

import argparse
import glob
import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def find_convnext_checkpoint(convnext_ckpt_arg):
    if convnext_ckpt_arg and convnext_ckpt_arg.lower() not in ("auto", ""):
        if os.path.exists(convnext_ckpt_arg):
            return convnext_ckpt_arg
        raise FileNotFoundError(f"ConvNeXt checkpoint not found: {convnext_ckpt_arg}")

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
    raise FileNotFoundError("Could not auto-locate ConvNeXt checkpoint. Pass --convnext_ckpt explicitly.")


def load_any_model(ckpt_path, model_name, img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share):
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
        stage_tag = f"Stage II{' + LoRA' if use_lora else ''}"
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
        stage_tag = f"Stage I{' + LoRA' if use_lora else ''}"

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[Loaded] {model_name} ({stage_tag}) from {ckpt_path} | missing={len(missing)}, unexpected={len(unexpected)}")
    return model.to(device).eval(), stage_tag


class SyncDualQueryDataset(Dataset):
    """
    Loads each CVUSA test ground panorama once, applies identical circular shift + FoV crop,
    and returns synchronized normalized + repeated tensors for BOTH DINOv2 and ConvNeXt.
    """

    def __init__(
        self,
        data_folder,
        fov,
        shift_fracs,
        dino_transform,
        conv_transform,
        dino_grd_w=756,
        conv_grd_w=768,
        apply_shift=True,
    ):
        self.data_folder = data_folder
        self.fov = fov
        self.shift_fracs = shift_fracs
        self.dino_transform = dino_transform
        self.conv_transform = conv_transform
        self.dino_grd_w = dino_grd_w
        self.conv_grd_w = conv_grd_w
        self.apply_shift = apply_shift

        df = pd.read_csv(f"{data_folder}/splits/val-19zl.csv", header=None)
        df = df.rename(columns={0: "sat", 1: "ground", 2: "ground_anno"})
        df["idx"] = df.sat.map(lambda x: int(x.split("/")[-1].split(".")[0]))
        self.images = df.ground.values
        self.labels = df.idx.values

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
            out = crop.repeat(1, 1, 2)
        elif fov == 270:
            out = crop.repeat(1, 1, 2)[:, :, :w]
        elif fov == 90:
            out = crop.repeat(1, 1, 4)
        elif fov == 70:
            out = crop.repeat(1, 1, 6)[:, :, :w]
        else:
            out = crop
        return out

    def __getitem__(self, index):
        bgr = cv2.imread(f"{self.data_folder}/{self.images[index]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s = self.shift_fracs[index]

        t_dino = self.dino_transform(image=rgb)["image"]
        t_conv = self.conv_transform(image=rgb)["image"]

        q_dino = self._crop_and_repeat(t_dino, self.fov, s, self.apply_shift)
        q_conv = self._crop_and_repeat(t_conv, self.fov, s, self.apply_shift)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return q_dino, q_conv, label

    def __len__(self):
        return len(self.images)


@torch.no_grad()
def extract_gallery(model, loader, device):
    feats, labels = [], []
    for img, ids in loader:
        img = img.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            f = F.normalize(model(img, mode=False), dim=-1)
        feats.append(f.float().cpu())
        labels.append(ids.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def extract_dual_queries(dino_model, conv_model, loader, device):
    qf_dino, qf_conv, q_labels = [], [], []
    for img_d, img_c, ids in loader:
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            fd = F.normalize(dino_model(img_d.to(device, non_blocking=True), mode=True), dim=-1)
            fc = F.normalize(conv_model(img_c.to(device, non_blocking=True), mode=True), dim=-1)
        qf_dino.append(fd.float().cpu())
        qf_conv.append(fc.float().cpu())
        q_labels.append(ids.long())
    return torch.cat(qf_dino, dim=0), torch.cat(qf_conv, dim=0), torch.cat(q_labels, dim=0)


def compute_metrics_and_hits(sims, q_labels, ref2index):
    """Exact HCL-Geo rank computation: counts gallery items strictly higher than GT."""
    gt_idx = torch.tensor([ref2index[int(x)] for x in q_labels.tolist()], device=sims.device)
    gt_sim = sims[torch.arange(len(q_labels), device=sims.device), gt_idx].unsqueeze(1)
    ranks = (sims > gt_sim).sum(dim=1)  # 0-indexed rank

    n = len(q_labels)
    top1_pct_k = n // 100
    metrics = {
        "R@1": float((ranks < 1).float().mean().item() * 100.0),
        "R@5": float((ranks < 5).float().mean().item() * 100.0),
        "R@10": float((ranks < 10).float().mean().item() * 100.0),
        "R@1%": float((ranks < top1_pct_k).float().mean().item() * 100.0),
    }
    hits_r1 = (ranks < 1).cpu().numpy()
    return metrics, hits_r1


def exact_mcnemar_p(hits_a, hits_b):
    """Overflow-safe two-sided exact binomial McNemar test using log-gamma."""
    import math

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_dir", default="/content/drive/MyDrive/cmp784_project/HCL-Geo-70FoV-Tuned", type=str)
    parser.add_argument("--data_folder", default="/content/dataset/cvusa", type=str)
    parser.add_argument(
        "--dinov2_ckpt",
        default="/content/drive/MyDrive/cmp784_project/HCL_Geo_runs/cvusa_dinov2_stage2_review_from_llrd_lora/review/best_model.pth",
        type=str,
    )
    parser.add_argument("--dinov2_model", default="vit_base_patch14_dinov2.lvd142m", type=str)
    parser.add_argument("--dinov2_img_size", default=378, type=int)
    parser.add_argument("--convnext_ckpt", default="auto", type=str)
    parser.add_argument("--convnext_model", default="convnext_base.fb_in22k_ft_in1k_384", type=str)
    parser.add_argument("--convnext_img_size", default=384, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--weight_dino", default=0.5, type=float, help="0.5 = (sim_dino + sim_conv) / 2")
    parser.add_argument(
        "--protocol",
        default="standard",
        choices=["standard", "random", "both"],
        help="'standard': matches CVUSADatasetEval (shift only at 360°); 'random': true random shift for 270..70 too.",
    )
    args = parser.parse_args()

    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    from HCL_Geo.dataset.cvusa_fov_360_180_70 import CVUSADatasetEval
    from HCL_Geo.transforms import get_transforms_val
    from HCL_Geo.utils import setup_system
    from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share, TimmModel_Review_Share

    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    conv_ckpt = find_convnext_checkpoint(args.convnext_ckpt)
    dino_model, dino_tag = load_any_model(
        args.dinov2_ckpt, args.dinov2_model, args.dinov2_img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share
    )
    conv_model, conv_tag = load_any_model(
        conv_ckpt, args.convnext_model, args.convnext_img_size, device, TimmModel_Contin_Share, TimmModel_Review_Share
    )

    d_cfg = dino_model.get_config()
    c_cfg = conv_model.get_config()
    d_sat_t, d_grd_t = get_transforms_val(
        (args.dinov2_img_size, args.dinov2_img_size), (140, 756), mean=d_cfg["mean"], std=d_cfg["std"]
    )
    c_sat_t, c_grd_t = get_transforms_val(
        (args.convnext_img_size, args.convnext_img_size), (140, 768), mean=c_cfg["mean"], std=c_cfg["std"]
    )

    # Extract satellite galleries once
    ref_dino = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="reference", transforms=d_sat_t)
    ref_conv = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="reference", transforms=c_sat_t)
    gal_dino, sat_labels_d = extract_gallery(
        dino_model, DataLoader(ref_dino, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True), device
    )
    gal_conv, sat_labels_c = extract_gallery(
        conv_model, DataLoader(ref_conv, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True), device
    )
    assert torch.equal(sat_labels_d, sat_labels_c), "Gallery ordering mismatch!"
    ref2index = {int(lbl): idx for idx, lbl in enumerate(sat_labels_d.tolist())}

    gal_dino_dev = gal_dino.to(device)
    gal_conv_dev = gal_conv.to(device)
    rng = np.random.RandomState(args.seed)
    shared_shifts = rng.uniform(0.0, 1.0, size=len(sat_labels_d))

    protocols = ["standard", "random"] if args.protocol == "both" else [args.protocol]
    fov_specs = [("360_know", 360), ("360", 360), ("270", 270), ("180", 180), ("90", 90), ("70", 70)]

    w_d = float(args.weight_dino)
    w_c = 1.0 - w_d

    for prot in protocols:
        print("\n" + "=" * 96)
        print(f"50/50 Score-Level Ensemble Evaluation | Protocol = {prot} | w_dino={w_d:.2f}, w_conv={w_c:.2f}")
        print(f"  DINOv2  : {args.dinov2_model} ({dino_tag})")
        print(f"  ConvNeXt: {args.convnext_model} ({conv_tag})")
        print("=" * 96)

        results = {}
        for name, fov in fov_specs:
            apply_shift = (name == "360") if prot == "standard" else (name != "360_know")
            ds = SyncDualQueryDataset(
                args.data_folder, fov, shared_shifts, d_grd_t, c_grd_t, apply_shift=apply_shift
            )
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            qd, qc, q_lbl = extract_dual_queries(dino_model, conv_model, loader, device)

            sim_d = qd.to(device) @ gal_dino_dev.T
            sim_c = qc.to(device) @ gal_conv_dev.T
            sim_e = w_d * sim_d + w_c * sim_c

            m_d, h_d = compute_metrics_and_hits(sim_d, q_lbl, ref2index)
            m_c, h_c = compute_metrics_and_hits(sim_c, q_lbl, ref2index)
            m_e, h_e = compute_metrics_and_hits(sim_e, q_lbl, ref2index)

            best_h = h_c if m_c["R@1"] >= m_d["R@1"] else h_d
            p_val, ens_only, best_only = exact_mcnemar_p(h_e, best_h)
            results[name] = {
                "dino": m_d,
                "conv": m_c,
                "ens": m_e,
                "p_vs_best": p_val,
                "ens_only": ens_only,
                "best_only": best_only,
            }

            print(
                f"{name:8s} | ConvNeXt: {m_c['R@1']:6.2f} / {m_c['R@5']:6.2f} / {m_c['R@10']:6.2f} "
                f"| DINOv2: {m_d['R@1']:6.2f} / {m_d['R@5']:6.2f} / {m_d['R@10']:6.2f} "
                f"| Ens(0.5): {m_e['R@1']:6.2f} / {m_e['R@5']:6.2f} / {m_e['R@10']:6.2f} "
                f"| Δ={m_e['R@1'] - max(m_c['R@1'], m_d['R@1']):+5.2f} (p={p_val:.2e}, {ens_only}/{best_only})"
            )

        # Print clean Markdown table across all 6 FoVs for single models + ensemble
        print("\n--- Clean Comparison Table Across All 6 FoVs (R@1 / R@5 / R@10) ---")
        print(f"| {'FoV':8s} | {'ConvNeXt-B (Single)':23s} | {'DINOv2 S8 (Single)':23s} | {'Ensemble (50/50)':23s} | {'Δ R@1 vs Best':13s} | {'McNemar p':10s} |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for f_name, _ in fov_specs:
            r = results[f_name]
            mc, md, me = r["conv"], r["dino"], r["ens"]
            delta = me["R@1"] - max(mc["R@1"], md["R@1"])
            print(
                f"| {f_name:8s} | {mc['R@1']:5.2f} / {mc['R@5']:5.2f} / {mc['R@10']:5.2f}   "
                f"| {md['R@1']:5.2f} / {md['R@5']:5.2f} / {md['R@10']:5.2f}   "
                f"| {me['R@1']:5.2f} / {me['R@5']:5.2f} / {me['R@10']:5.2f}   "
                f"| {delta:+6.2f} pts    | {r['p_vs_best']:.2e}   |"
            )

        # Print ready-to-paste LaTeX rows for [360, 180, 90, 70]
        print("\n--- Ready-to-Paste LaTeX Rows (R@1 / R@5 / R@10 @ 360°, 180°, 90°, 70°) ---")
        for key, label in [
            ("conv", f"ConvNeXt-B ({conv_tag})"),
            ("dino", f"DINOv2 S8 ({dino_tag})"),
            ("ens", "Ensemble: DINOv2 + ConvNeXt (Mean Sim)"),
        ]:
            cells = []
            for f_name in ["360", "180", "90", "70"]:
                m = results[f_name][key]
                cells.append(f"{m['R@1']:.1f} & {m['R@5']:.1f} & {m['R@10']:.1f}")
            print(f"{label:40s} & Unified model & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
