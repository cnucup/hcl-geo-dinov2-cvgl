"""
Additive Stage I continual training script (e.g., T4 70° from LLRD T3) with
CLS || Signed-GeM token pooling and matched teacher distillation, leaving old code untouched.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import re
import sys
import time
import shutil
import pickle
import argparse
from collections import defaultdict

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)

from HCL_Geo.dataset.cvusa import CVUSADatasetEval, CVUSADatasetTrain
from HCL_Geo.transforms import get_transforms_train, get_transforms_val
from HCL_Geo.utils import (
    AverageMeter,
    setup_system,
    Logger,
    save_checkpoint_atomic,
    load_resume_checkpoint,
    append_metrics_csv,
    resolve_gps_dict_path,
)
from HCL_Geo.evaluate.cvusa_and_cvact import evaluate, calc_sim
from HCL_Geo.loss import InfoNCE_noise
from HCL_Geo.model_contin_agg import TimmModel_Contin_Share_Agg, TimmModel_Share_Agg
from HCL_Geo.lora import mark_only_lora_and_heads_trainable


parser = argparse.ArgumentParser(description="HCL-Geo Stage I Continual Training with Token Aggregation")
parser.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", type=str)
parser.add_argument("--img_size", default=378, type=int)
parser.add_argument("--mixed_precision", action="store_true")
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--epochs", default=40, type=int)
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
parser.add_argument("--limit_Fov", default=70, type=int)
parser.add_argument("--noise", default=360, type=int)
parser.add_argument("--continue_learn", default=None, type=str)
parser.add_argument("--teacher_path", default=None, type=str)
parser.add_argument("--use_lora", action="store_true")
parser.add_argument("--lora_r", default=16, type=int)
parser.add_argument("--lora_alpha", default=32.0, type=float)
parser.add_argument("--distill_weight", default=0.25, type=float)
parser.add_argument("--noise_weight", default=0.10, type=float)
parser.add_argument("--no_repeat_fov", action="store_true")
parser.add_argument("--save_subdir", default="70_clsgem", type=str)
parser.add_argument("--grad_checkpointing", action="store_true")
parser.add_argument("--backbone_lr", default=0.0001, type=float)
parser.add_argument("--layer_decay", default=0.7, type=float)
parser.add_argument("--pool_mode", default="cls_gem", choices=["cls", "cls_mean", "cls_gem", "gem"])
parser.add_argument("--gem_p_init", default=1.5, type=float)
parser.add_argument("--proj_dim", default=0, type=int)


def train_epoch(args, model, dataloader, loss_function, optimizer, scheduler=None, scaler=None, model_teacher=None):
    model.train()
    if model_teacher is not None:
        model_teacher.eval()
    losses = AverageMeter()
    time.sleep(0.1)
    optimizer.zero_grad(set_to_none=True)

    base_m = model.module if hasattr(model, "module") else model
    bar = tqdm(dataloader, total=len(dataloader)) if args.verbose else dataloader

    for query, query_fov, reference, ids, noise_label in bar:
        cur_p = float(base_m.aggregator.gem_p.detach().item()) if base_m.aggregator.gem_p is not None else 1.5
        with autocast(enabled=(scaler is not None)):
            query = query.to(args.device)
            reference = reference.to(args.device)
            query_fov = query_fov.to(args.device)
            noise_label = noise_label.to(args.device)

            teacher_full, features1_fov = None, None
            if model_teacher is not None:
                with torch.no_grad():
                    teacher_full, features1_fov = model_teacher.forward_query_and_fov(
                        img1=query, noise_pred=noise_label, limit_FoV=args.limit_Fov, teacher_gem_p=cur_p
                    )

            if args.noise == 360:
                features1, features2, noise_pred = model(img1=query_fov, img2=reference, teacher=teacher_full)
            else:
                features1, features2, noise_pred = model(img1=query_fov, img2=reference)

            logit_scale = base_m.logit_scale.exp()
            if args.noise == 360 and model_teacher is not None:
                loss = loss_function(features1, features2, noise_pred, noise_label, features1_fov, None, logit_scale)
            elif args.noise == 360:
                loss = loss_function(features1, features2, noise_pred=noise_pred, noise_gt=noise_label, logit_scale=logit_scale)
            else:
                loss = loss_function(features1, features2, logit_scale=logit_scale)
            losses.update(loss.item())

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.clip_grad:
                torch.nn.utils.clip_grad_value_(model.parameters(), args.clip_grad)
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        if args.scheduler in ("polynomial", "cosine", "constant") and scheduler is not None:
            scheduler.step()

        if args.verbose:
            bar.set_postfix(loss=f"{loss.item():.4f}", loss_avg=f"{losses.avg:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

    if args.verbose:
        bar.close()
    return losses.avg


if __name__ == "__main__":
    args = parser.parse_args()
    subdir = args.save_subdir if args.save_subdir else str(args.limit_Fov)
    model_path = f"{args.model_path}/{subdir}"
    os.makedirs(model_path, exist_ok=True)
    shutil.copyfile(__file__, f"{model_path}/train.py")

    sys.stdout = Logger(os.path.join(model_path, "log.txt"))
    setup_system(seed=args.seed, cudnn_benchmark=args.cudnn_benchmark, cudnn_deterministic=False)

    print(
        f"\nModel: {args.model} | Stage I FoV={args.limit_Fov}° | pool_mode={args.pool_mode} "
        f"(gem_p_init={args.gem_p_init}, proj_dim={args.proj_dim})"
    )

    model_teacher = None
    if args.teacher_path:
        model_teacher = TimmModel_Share_Agg(
            args.model, pretrained=True, img_size=args.img_size, teacher_path=args.teacher_path,
            use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha, pool_mode=args.pool_mode,
        )
        for p in model_teacher.parameters():
            p.requires_grad = False

    model = TimmModel_Contin_Share_Agg(
        args.model, pretrained=True, img_size=args.img_size, continue_learn=args.continue_learn,
        use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        pool_mode=args.pool_mode, gem_p_init=args.gem_p_init, proj_dim=args.proj_dim,
    )
    if args.continue_learn:
        sd = torch.load(args.continue_learn, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd, strict=False)

    data_config = model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    img_size = (args.img_size // 14) * 14
    image_size_sat = (img_size, img_size)
    img_size_ground = (140, 756)

    if args.checkpoint_start:
        model.load_state_dict(torch.load(args.checkpoint_start, map_location="cpu", weights_only=False), strict=False)

    if torch.cuda.device_count() > 1 and args.gpu_ids > 1:
        model = torch.nn.DataParallel(model, device_ids=(0, 1))
    if model_teacher is not None:
        model_teacher = model_teacher.to(args.device)
    model = model.to(args.device)
    if args.grad_checkpointing:
        model.set_grad_checkpointing(True)
        print("Gradient checkpointing enabled.")

    if args.use_lora:
        mark_only_lora_and_heads_trainable(model)
        base_m = model.module if hasattr(model, "module") else model
        for p in base_m.aggregator.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True

    base_m = model.module if hasattr(model, "module") else model
    print(f"Output descriptor dim: {base_m.aggregator.out_dim}")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / Total parameters: {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)\n")

    sat_transforms_train, ground_transforms_train = get_transforms_train(image_size_sat, img_size_ground, mean=mean, std=std)
    train_dataset = CVUSADatasetTrain(
        data_folder=args.data_folder, transforms_query=ground_transforms_train, transforms_reference=sat_transforms_train,
        prob_flip=args.prob_flip, prob_rotate=args.prob_rotate, shuffle_batch_size=args.batch_size,
        limit_fov=args.limit_Fov, noise=args.noise, no_repeat_fov=args.no_repeat_fov,
    )
    pw = args.num_workers > 0
    eval_bs = args.batch_size * 2
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=not args.custom_sampling, pin_memory=True, persistent_workers=pw)

    sat_transforms_val, ground_transforms_val = get_transforms_val(image_size_sat, img_size_ground, mean=mean, std=std)
    reference_dataset_test = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="reference", transforms=sat_transforms_val)
    reference_dataloader_test = DataLoader(reference_dataset_test, batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=pw)
    query_dataset_test = CVUSADatasetEval(data_folder=args.data_folder, split="test", img_type="query", transforms=ground_transforms_val, limit_fov=args.limit_Fov, noise=args.noise, no_repeat_fov=args.no_repeat_fov)
    query_dataloader_test = DataLoader(query_dataset_test, batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=pw)

    resolved_gps_path = resolve_gps_dict_path(args.gps_dict_path, args.data_folder, args.model_path)
    if args.gps_sample and resolved_gps_path and os.path.exists(resolved_gps_path):
        print(f"Loading GPS hard-negative dictionary from: {resolved_gps_path}")
        with open(resolved_gps_path, "rb") as f:
            sim_dict = pickle.load(f, encoding="iso-8859-1")
    else:
        sim_dict = None

    query_dataloader_train, reference_dataloader_train = None, None
    if args.sim_sample:
        query_dataloader_train = DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="train", img_type="query", transforms=ground_transforms_val, limit_fov=args.limit_Fov, noise=args.noise, no_repeat_fov=args.no_repeat_fov), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=pw)
        reference_dataloader_train = DataLoader(CVUSADatasetEval(data_folder=args.data_folder, split="train", img_type="reference", transforms=sat_transforms_val), batch_size=eval_bs, num_workers=args.num_workers, shuffle=False, pin_memory=True, persistent_workers=pw)

    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    loss_function = InfoNCE_noise(loss_function=loss_fn, device=args.device, distill_weight=args.distill_weight, noise_weight=args.noise_weight)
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
            elif clean_name.startswith(("model.patch_embed", "model.pos_embed", "model.cls_token", "model.norm_pre")):
                p_lr = base_bb_lr * (args.layer_decay ** 12)
            else:
                p_lr = args.lr
            lr_buckets[p_lr].append(p)
        param_groups = [{"params": lr_buckets[v], "lr": v} for v in sorted(lr_buckets.keys(), reverse=True)]
        print(f"Layer-wise param groups (heads={args.lr:.2e}, bb_base={base_bb_lr:.2e}, decay={args.layer_decay})")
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
        evaluate(config=args, model=model, reference_dataloader=reference_dataloader_test, query_dataloader=query_dataloader_test, ranks=[1, 5, 10], step_size=1000, cleanup=True)
        if args.sim_sample:
            _, sim_dict = calc_sim(config=args, model=model, reference_dataloader=reference_dataloader_train, query_dataloader=query_dataloader_train, ranks=[1, 5, 10], step_size=1000, cleanup=True)

    start_epoch, best_score, sim_dict = load_resume_checkpoint(model_path, model, optimizer, scheduler=scheduler, scaler=scaler, sim_dict=sim_dict, device=args.device, steps_per_epoch=len(train_dataloader))
    if start_epoch >= args.epochs:
        print(f"\n[Auto-Resume] Completed ({start_epoch}/{args.epochs} epochs). Skipping!")
        sys.exit(0)

    if args.custom_sampling:
        train_dataloader.dataset.shuffle(sim_dict, neighbour_select=args.neighbour_select, neighbour_range=args.neighbour_range)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        print(f"\n{'-' * 30}[Epoch: {epoch}]{'-' * 30}")
        train_loss = train_epoch(args, model, train_dataloader, loss_function, optimizer, scheduler=scheduler, scaler=scaler, model_teacher=model_teacher)
        current_lr = optimizer.param_groups[0]["lr"]
        gem_info = f", gem_p = {base_m.aggregator.gem_p.item():.4f}" if base_m.aggregator.gem_p is not None else ""
        print(f"Epoch: {epoch}, Train Loss = {train_loss:.4f}, Lr = {current_lr:.6f}{gem_info}")

        r1_eval = None
        if (epoch % args.eval_epoch == 0 and epoch != 0) or epoch == args.epochs:
            print("\n" + "-" * 30 + "[Evaluate]" + "-" * 30)
            r1_test = evaluate(config=args, model=model, reference_dataloader=reference_dataloader_test, query_dataloader=query_dataloader_test, ranks=[1, 5, 10], step_size=1000, cleanup=True)
            r1_eval = round(float(r1_test), 4)
            if args.sim_sample:
                _, sim_dict = calc_sim(config=args, model=model, reference_dataloader=reference_dataloader_train, query_dataloader=query_dataloader_train, ranks=[1, 5, 10], step_size=1000, cleanup=True)
            state_to_save = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state_to_save, f"{model_path}/weights_e{epoch}_{r1_test:.4f}.pth")
            if r1_test > best_score:
                best_score = r1_test
                torch.save(state_to_save, f"{model_path}/best_model.pth")
                print(f"[Best Model Updated] New best R@1: {best_score:.4f} saved to {model_path}/best_model.pth")

        append_metrics_csv(model_path, {"epoch": epoch, "train_loss": round(float(train_loss), 4), "lr": round(float(current_lr), 8), "r1_test": r1_eval if r1_eval is not None else "", "best_r1": round(float(best_score), 4)})
        save_checkpoint_atomic(model_path, epoch, model, optimizer, scheduler, scaler, best_score, sim_dict)
        if args.custom_sampling:
            train_dataloader.dataset.shuffle(sim_dict, neighbour_select=args.neighbour_select, neighbour_range=args.neighbour_range)

    final_state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(final_state, f"{model_path}/weights_end.pth")
