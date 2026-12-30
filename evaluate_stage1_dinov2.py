import os
import argparse
import torch
from torch.utils.data import DataLoader

from HCL_Geo.dataset.cvusa import CVUSADatasetEval
from HCL_Geo.transforms import get_transforms_val
from HCL_Geo.utils import setup_system
from HCL_Geo.evaluate.cvusa_and_cvact import evaluate
from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Contin_Share


parser = argparse.ArgumentParser(description="Evaluate HCL-Geo Stage I Model across Limited FoVs")
parser.add_argument('--model', default='vit_base_patch14_dinov2.lvd142m', type=str)
parser.add_argument('--img_size', default=378, type=int)
parser.add_argument('--data_folder', required=True, type=str)
parser.add_argument('--checkpoint', required=True, type=str, help="Path to best_model.pth")
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--num_workers', default=2, type=int)
parser.add_argument('--device', default='cuda', type=str)
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--normalize_features', action='store_true', default=True)
parser.add_argument('--verbose', action='store_true', default=True)
parser.add_argument('--use_lora', action='store_true',
                    help='enable LoRA parameter-efficient fine-tuning on ViT attention projections')
parser.add_argument('--lora_r', default=16, type=int, help='LoRA rank r')
parser.add_argument('--lora_alpha', default=32.0, type=float, help='LoRA scaling alpha')
parser.add_argument('--no_repeat_fov', action='store_true',
                    help='Evaluate limited-FoV queries using native un-repeated crop width')


if __name__ == '__main__':
    args = parser.parse_args()
    setup_system(seed=args.seed, cudnn_benchmark=True, cudnn_deterministic=False)

    model = TimmModel_Contin_Share(
        args.model,
        pretrained=False,
        img_size=args.img_size,
        continue_learn=args.checkpoint,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict, strict=False)
    model = model.to(args.device)
    model.eval()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nLoaded Checkpoint: {args.checkpoint}")
    print(f"Backbone: {args.model} | Total Parameters: {total_params:,} | Trainable Parameters: {trainable_params:,}")

    data_config = model.get_config()
    mean, std = data_config["mean"], data_config["std"]
    if "vit" in args.model or "dinov2" in args.model:
        img_size = (args.img_size // 14) * 14
        image_size_sat = (img_size, img_size)
        img_size_ground = (140, 756)
    else:
        image_size_sat = (args.img_size, args.img_size)
        img_size_ground = (140, 768)

    sat_transforms_val, ground_transforms_val = get_transforms_val(
        image_size_sat, img_size_ground, mean=mean, std=std
    )

    reference_dataset_test = CVUSADatasetEval(
        data_folder=args.data_folder,
        split="test",
        img_type="reference",
        transforms=sat_transforms_val,
    )
    reference_dataloader_test = DataLoader(
        reference_dataset_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    print("\n" + "=" * 70)
    print("Stage I Evaluation across FoVs (360°, 180°, 90°, 70° - Unknown Orientation)")
    print("=" * 70)

    for fov in [360, 180, 90, 70]:
        print(f"\n--- Evaluating FoV = {fov}° (noise=360) ---")
        query_dataset_test = CVUSADatasetEval(
            data_folder=args.data_folder,
            split="test",
            img_type="query",
            transforms=ground_transforms_val,
            limit_fov=fov,
            noise=360,
            no_repeat_fov=args.no_repeat_fov,
        )
        query_dataloader_test = DataLoader(
            query_dataset_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=True,
        )
        evaluate(
            config=args,
            model=model,
            reference_dataloader=reference_dataloader_test,
            query_dataloader=query_dataloader_test,
            ranks=[1, 5, 10],
            step_size=1000,
            cleanup=True,
        )
