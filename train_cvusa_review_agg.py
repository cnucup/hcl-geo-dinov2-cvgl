"""
Additive Stage II Review training script with post-expert token aggregation
(e.g., --pool_mode cls_gem or cls_mean), keeping all existing repo files untouched.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import re
import sys
import shutil
import pickle
import argparse
from collections import defaultdict

import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from transformers import (
    get_constant_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)

from HCL_Geo.dataset.cvusa_fov_360_180_70 import CVUSADatasetEval, CVUSADatasetTrain
from HCL_Geo.transforms import get_transforms_train, get_transforms_val
from HCL_Geo.utils import (
    setup_system,
    Logger,
    save_checkpoint_atomic,
    load_resume_checkpoint,
    append_metrics_csv,
    resolve_gps_dict_path,
)
from HCL_Geo.trainer_class import train
from HCL_Geo.evaluate.cvusa_and_cvact_class import evaluate, calc_sim
from HCL_Geo.loss import InfoNCE_class
from HCL_Geo.model_review_agg import TimmModel_Review_Share_Agg


parser = argparse.ArgumentParser(description="HCL-Geo Stage II Review with Token Aggregation")
parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", type=str)
parser.add_argument("--img_size", default=378, type=int)
parser.add_argument("--mixed_precision", action="store_true")
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--epochs", default=20, type=int)
parser.add_argument("--batch_size", default=128, type=int)
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--gpu_id", default=1, type=int)
parser.add_argument("--gpu_ids", default=1, type=int)
parser.add_argument("--custom_sampling", action="store_true")
parser.add_argument("--gps_sample", action="store_true")
parser.add_argument("--sim_sample", action="store_true")
parser.add_argument("--neighbour_select", default=16, type=int)
parser.add_argument("--neighbour_range", default=128, type=int)
parser.add_argument("--gps_dict_path", default="", type=str)
parser.add_argument("--eval_epoch", default=4, type=int)
parser.add_argument("--normalize_features", action="store_true")
parser.add_argument("--clip_grad", default=100.0, type=float)
parser.add_argument("--label_smoothing", default=0.1, type=float)
parser.add_argument("--lr", default=0.0001, type=float)
parser.add_argument("--scheduler", default="cosine", type=str)
parser.add_argument("--warmup_epochs", default=2, type=int)
parser.add_argument("--lr_end", default=0.00001, type=float)
parser.add_argument("--data_folder", default="", type=str)
parser.add_argument("--prob_rotate", default=0.0, type=float)
parser.add_argument("--prob_flip", default=0.0, type=float)
parser.add_argument("--model_path", default="", type=str)
parser.add_argument("--zero_shot", action="store_true")
parser.add_argument("--checkpoint_start", default="", type=str)
parser.add_argument("--num_workers", default=4, type=int)
parser.add_argument("--device", default="cuda", type=str)
parser.add_argument("--cudnn_benchmark", action="store_true")
parser.add_argument("--limit_Fov", default=360, type=int)
parser.add_argument("--Fov_Mix", default=0, type=int)
parser.add_argument("--continue_learn", default=None, type=str)
parser.add_argument("--num_expert_blocks", default=1, type=int)
parser.add_argument("--use_lora", action="store_true")
parser.add_argument("--lora_r", default=16, type=int)
parser.add_argument("--lora_alpha", default=32.0, type=float)
parser.add_argument("--grad_checkpointing", action="store_true")
parser.add_argument("--backbone_lr", default=-1.0, type=float)
parser.add_argument("--layer_decay", default=1.0, type=float)
parser.add_argument("--heads_only", action="store_true")
parser.add_argument("--pool_mode", default="cls_gem", choices=["cls", "cls_mean", "cls_gem", "gem"])
parser.add_argument("--gem_p_init", default=1.5, type=float)
parser.add_argument("--proj_dim", default=0, type=int, help="0 preserves raw dim (1536 for cls_*); >0 adds linear proj")


def eval_all_fovs(args, model, ref_loader, q_loaders, eval_sim=False, ref_train=None, q_train=None):
    r1_360_know = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["360_know"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=360)
    r1_360 = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["360"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=360)
    r1_270 = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["270"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=270)
    r1_180 = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["180"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=180)
    r1_90 = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["90"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=90)
    r1_70 = evaluate(config=args, model=model, reference_dataloader=ref_loader, query_dataloader=q_loaders["70"], ranks=[1, 5, 10], step_size=1000, cleanup=True, limit_fov=70)

    sim_dict = None
    if eval_sim and ref_train is not None and q_train is not None:
        _, sim_dict = calc_sim(config=args, model=model, reference_dataloader=ref_train, query_dataloader=q_train, ranks=[1, 5, 10], step_size=1000, cleanup=True)
    return (r1_360_know, r1_360, r1_270, r1_180, r1_90, r1_70), sim_dict


if __name__ == "__main__":
    args = parser.parse_args()
    model_path = f"{args.model_path}/review"
    os.makedirs(model_path, exist_ok=True)
    shutil.copyfile(__file__, f"{model_path}/train.py")

    sys.stdout = Logger(os.path.join(model_path, "log.txt"))
    setup_system(seed=args.seed, cudnn_benchmark=args.cudnn_benchmark, cudnn_deterministic=False)

    print(
        f"\nModel: {args.model} | pool_mode: {args.pool_mode} (gem_p_init={args.gem_p_init}, proj_dim={args.proj_dim}) "
        f"| num_expert_blocks: {args.num_expert_blocks} | use_lora: {args.use_lora} (r={args.lora_r}, alpha={args.lora_alpha})"
    )

    model = TimmModel_Review_Share_Agg(
        args.model,
        pretrained=True,
        img_size=args.img_size,
        continue_learn=args.continue_learn,
        num_expert_blocks=args.num_expert_blocks,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        pool_mode=args.pool_mode,
        gem_p_init=args.gem_p_init,
        proj_dim=args.proj_dim,
    )

    data_config = model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    img_size = (args.img_size // 14) * 14
    image_size_sat = (img_size, img_size)
    img_size_ground = (140, 756)

    if args.checkpoint_start:
        print("Start from:", args.checkpoint_start)
        sd = torch.load(args.checkpoint_start, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=False)

    if torch.cuda.device_count() > 1 and args.gpu_ids > 1:
        model = torch.nn.DataParallel(model, device_ids=(0, 1))

    model = model.to(args.device)
    if args.grad_checkpointing:
        model.set_grad_checkpointing(True)
        print("Gradient checkpointing enabled.")

    base_m = model.module if hasattr(model, "module") else model
    print(f"Output descriptor dim: {base_m.aggregator.out_dim}")

    if args.heads_only:
        for p in base_m.model.parameters():
            p.requires_grad = False
        print("Heads-only mode enabled: shared trunk (model.model) frozen.")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{trainable_params:,} training parameters / {total_params:,} total parameters ({100.0 * trainable_params / max(total_params, 1):.2f}%).")

    sat_transforms_train, ground_transforms_train = get_transforms_train(image_size_sat, img_size_ground, mean=mean, std=std)
    train_dataset = CVUSADatasetTrain(
        data_folder=args.data_folder,
        transforms_query=ground_transforms_train,
        transforms_reference=sat_transforms_train,
        prob_flip=args.prob_flip,
        prob_rotate=args.prob_rotate,
        shuffle_batch_size=args.batch_size,
    )
    use_pw = args.num_workers > 0
    eval_bs = args.batch_size * 2

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=not args.custom_sampling,
        pin_memory=True,
        persistent_workers=use_pw,
    )

    sat_transforms_val, ground_transforms_val = get_transforms_val(image_size_sat, img_size_ground, mean=mean, std=std)
    reference_dataset_test = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="reference", transforms=sat_transforms_val)
    reference_dataloader_test = DataLoader(reference_dataset_test, batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw)

    q_loaders = {
        "360_know": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=360), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
        "360": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=360, noise=360), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
        "270": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=270, noise=360), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
        "180": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=180), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
        "90": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=90), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
        "70": DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=70), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw),
    }

    resolved_gps_path = resolve_gps_dict_path(args.gps_dict_path, args.data_folder, args.model_path)
    if args.gps_sample and resolved_gps_path and os.path.exists(resolved_gps_path):
        print(f"Loading GPS hard-negative dictionary from: {resolved_gps_path}")
        with open(resolved_gps_path, "rb") as f:
            sim_dict = pickle.load(f, encoding="iso-8859-1")
    else:
        sim_dict = None

    query_dataloader_train, reference_dataloader_train = None, None
    if args.sim_sample:
        query_dataloader_train = DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="train", img_type="query", transforms=ground_transforms_val), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw)
        reference_dataloader_train = DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="train", img_type="reference", transforms=sat_transforms_val), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=use_pw)

    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    loss_function = InfoNCE_class(loss_function=loss_fn, device=args.device)
    scaler = GradScaler(init_scale=2.0 ** 10) if args.mixed_precision else None

    if args.backbone_lr >= 0 or args.layer_decay < 1.0:
        base_bb_lr = args.backbone_lr if args.backbone_lr >= 0 else args.lr
        lr_buckets = defaultdict(list)
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            clean_name = pname[len("module."):] if pname.startswith("module.") else pname
            m = re.match(r"^model\.blocks\.(\d+)\.", clean_name)
            if m:
                p_lr = base_bb_lr * (args.layer_decay ** (11 - int(m.group(1))))
            elif clean_name.startswith("model."):
                p_lr = base_bb_lr * (args.layer_decay ** 12)
            else:
                p_lr = args.lr
            lr_buckets[p_lr].append(p)
        param_groups = [{"params": lr_buckets[lr_val], "lr": lr_val} for lr_val in sorted(lr_buckets.keys(), reverse=True)]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    train_steps = len(train_dataloader) * args.epochs
    warmup_steps = len(train_dataloader) * args.warmup_epochs
    if args.scheduler == "polynomial":
        scheduler = get_polynomial_decay_schedule_with_warmup(optimizer, num_training_steps=train_steps, lr_end=args.lr_end, power=1.5, num_warmup_steps=warmup_steps)
    elif args.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_training_steps=train_steps, num_warmup_steps=warmup_steps)
    elif args.scheduler == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    else:
        scheduler = None

    if args.zero_shot:
        print("\n" + "-" * 30 + "[Zero Shot]" + "-" * 30)
        _, sim_zs = eval_all_fovs(args, model, reference_dataloader_test, q_loaders, eval_sim=args.sim_sample, ref_train=reference_dataloader_train, q_train=query_dataloader_train)
        if sim_zs is not None:
            sim_dict = sim_zs

    start_epoch, best_score, sim_dict = load_resume_checkpoint(
        model_path, model, optimizer, scheduler=scheduler, scaler=scaler, sim_dict=sim_dict, device=args.device, steps_per_epoch=len(train_dataloader)
    )
    if start_epoch >= args.epochs:
        print(f"\n[Auto-Resume] Completed ({start_epoch}/{args.epochs} epochs). Skipping!")
        sys.exit(0)

    if args.custom_sampling:
        train_dataloader.dataset.shuffle(sim_dict, neighbour_select=args.neighbour_select, neighbour_range=args.neighbour_range)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        print(f"\n{'-' * 30}[Epoch: {epoch}]{'-' * 30}")
        train_loss = train(args, model, dataloader=train_dataloader, loss_function=loss_function, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
        current_lr = optimizer.param_groups[0]["lr"]
        gem_info = f", gem_p = {base_m.aggregator.gem_p.item():.4f}" if base_m.aggregator.gem_p is not None else ""
        print(f"Epoch: {epoch}, Train Loss = {train_loss:.4f}, Lr = {current_lr:.6f}{gem_info}")

        row_metrics = {
            "epoch": epoch,
            "train_loss": round(float(train_loss), 4),
            "lr": round(float(current_lr), 8),
            "r1_360_know": "", "r1_360": "", "r1_270": "", "r1_180": "", "r1_90": "", "r1_70": "",
            "avg_r1": "", "best_avg_r1": round(float(best_score), 4),
        }

        if (epoch % args.eval_epoch == 0 and epoch != 0) or epoch == args.epochs:
            print("\n" + "-" * 30 + "[Evaluate]" + "-" * 30)
            (r1_360k, r1_360, r1_270, r1_180, r1_90, r1_70), sim_new = eval_all_fovs(
                args, model, reference_dataloader_test, q_loaders, eval_sim=args.sim_sample, ref_train=reference_dataloader_train, q_train=query_dataloader_train
            )
            if sim_new is not None:
                sim_dict = sim_new
            avg_r1 = (r1_360k + r1_360 + r1_270 + r1_180 + r1_90 + r1_70) / 6.0
            state_to_save = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(
                state_to_save,
                f"{model_path}/weights_e{epoch}_360know_{r1_360k:.4f}_360_{r1_360:.4f}_270_{r1_270:.4f}_180_{r1_180:.4f}_90_{r1_90:.4f}_70_{r1_70:.4f}.pth",
            )
            if avg_r1 > best_score:
                best_score = avg_r1
                torch.save(state_to_save, f"{model_path}/best_model.pth")
                print(f"[Best Model Updated] New best Avg R@1: {best_score:.4f} saved to {model_path}/best_model.pth")

            row_metrics.update({
                "r1_360_know": round(float(r1_360k), 4),
                "r1_360": round(float(r1_360), 4),
                "r1_270": round(float(r1_270), 4),
                "r1_180": round(float(r1_180), 4),
                "r1_90": round(float(r1_90), 4),
                "r1_70": round(float(r1_70), 4),
                "avg_r1": round(float(avg_r1), 4),
                "best_avg_r1": round(float(best_score), 4),
            })

        append_metrics_csv(model_path, row_metrics)
        save_checkpoint_atomic(model_path, epoch, model, optimizer, scheduler, scaler, best_score, sim_dict)
        if args.custom_sampling:
            train_dataloader.dataset.shuffle(sim_dict, neighbour_select=args.neighbour_select, neighbour_range=args.neighbour_range)

    final_state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(final_state, f"{model_path}/weights_end.pth")
