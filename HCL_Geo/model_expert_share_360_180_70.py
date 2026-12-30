import os
import copy
import torch
import timm
import numpy as np
import torch.nn as nn
from einops import rearrange, repeat
import torch.nn.functional as F
from .lora import apply_lora_to_vit


def _create_backbone(model_name, pretrained=True, img_size=378, use_lora=False, lora_r=16, lora_alpha=32.0):
    if "vit" in model_name or "dinov2" in model_name:
        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        if use_lora:
            backbone = apply_lora_to_vit(backbone, r=lora_r, alpha=lora_alpha)
        return backbone
    local_weights = "convnext_base_22k_1k_384.pth"
    if pretrained and os.path.exists(local_weights):
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            pretrained_cfg_overlay=dict(file=local_weights),
        )
    return timm.create_model(model_name, pretrained=pretrained, num_classes=0)


def init_weight_share(model, ckpt_path, lora_alpha=32.0):
    tmp_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(tmp_dict, dict) and 'model_state_dict' in tmp_dict:
        tmp_dict = tmp_dict['model_state_dict']

    cleaned_dict = {}
    for k, v in tmp_dict.items():
        if k == 'logit_scale' or 'pred' in k or 'predict_model' in k:
            continue
        clean_k = k[len('model.'):] if k.startswith('model.') else k
        cleaned_dict[clean_k] = v

    model_dict = model.state_dict()
    matched = 0
    for k in list(model_dict.keys()):
        if k in cleaned_dict and model_dict[k].shape == cleaned_dict[k].shape:
            model_dict[k] = cleaned_dict[k]
            matched += 1
        elif '.base_layer.' in k:
            # Target model has LoRA, checkpoint is standard full-finetuned
            non_lora_k = k.replace('.base_layer.', '.')
            if non_lora_k in cleaned_dict and model_dict[k].shape == cleaned_dict[non_lora_k].shape:
                model_dict[k] = cleaned_dict[non_lora_k]
                matched += 1
        elif k.endswith('.weight') and k.replace('.weight', '.base_layer.weight') in cleaned_dict:
            # Target model is standard, checkpoint has LoRA -> merge W + (alpha/r) * B @ A
            base_k = k.replace('.weight', '.base_layer.weight')
            lora_A_k = k.replace('.weight', '.lora_A')
            lora_B_k = k.replace('.weight', '.lora_B')
            w = cleaned_dict[base_k].clone()
            if lora_A_k in cleaned_dict and lora_B_k in cleaned_dict:
                A = cleaned_dict[lora_A_k]
                B = cleaned_dict[lora_B_k]
                r = A.shape[0]
                w = w + (lora_alpha / float(r)) * (B @ A)
            model_dict[k] = w
            matched += 1
        elif k.endswith('.bias') and k.replace('.bias', '.base_layer.bias') in cleaned_dict:
            base_k = k.replace('.bias', '.base_layer.bias')
            model_dict[k] = cleaned_dict[base_k]
            matched += 1

    print(f'Loaded {matched}/{len(model_dict)} backbone tensors from {ckpt_path}')
    model.load_state_dict(model_dict, strict=False)
    return model


class LastExpert(nn.Module):
    def __init__(self, model_name, continue_learn=None, num_expert_blocks=1, use_lora=False, lora_r=16, lora_alpha=32.0):
        super(LastExpert, self).__init__()
        self.is_vit = ("vit" in model_name or "dinov2" in model_name)
        self.grad_checkpointing = False
        expert = _create_backbone(
            model_name,
            pretrained=True,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        if continue_learn is not None:
            expert = init_weight_share(expert, continue_learn, lora_alpha=lora_alpha)

        if self.is_vit:
            # Stage II (Review) for ViT/DINOv2: last k transformer blocks + final norm
            self.blocks = copy.deepcopy(expert.blocks[-num_expert_blocks:])
            self.norm = copy.deepcopy(expert.norm)
            self.fc_norm = copy.deepcopy(getattr(expert, 'fc_norm', nn.Identity()))
            for name, p in self.named_parameters():
                if use_lora:
                    p.requires_grad = ("lora_A" in name or "lora_B" in name or "norm" in name)
                else:
                    p.requires_grad = True
        else:
            # Original ConvNeXt shallow expert structure
            self.expert = nn.Sequential(
                expert.stages[3].blocks[-1],
                expert.head
            )

    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    def forward(self, x):
        if self.is_vit:
            for blk in self.blocks:
                if getattr(self, 'grad_checkpointing', False) and self.training:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            x = self.norm(x)
            cls_token = self.fc_norm(x[:, 0])
            return cls_token
        return self.expert(x)


class TimmModel_Share(nn.Module):
    """
    Panoramic Teacher Model for Stage I (Learn).
    Supports both DINOv2 ViT-B/14 (patch-token grid shift & crop) and ConvNeXt-B, with or without LoRA.
    """

    def __init__(self,
                 model_name,
                 pretrained=True,
                 img_size=378,
                 teacher_path=None,
                 use_lora=False,
                 lora_r=16,
                 lora_alpha=32.0):

        super(TimmModel_Share, self).__init__()

        self.img_size = img_size
        self.model_name = model_name
        self.is_vit = ("vit" in model_name or "dinov2" in model_name)

        self.model = _create_backbone(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        if teacher_path is not None:
            self.model = init_weight_share(self.model, teacher_path, lora_alpha=lora_alpha)

        self.embed_dim = getattr(self.model, 'num_features', 768)
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_config(self):
        data_config = timm.data.resolve_model_data_config(self.model)
        return data_config

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)
        for m in self.modules():
            if isinstance(m, LastExpert):
                m.set_grad_checkpointing(enable)

    def forward_query_and_fov(self, img1, noise_pred, limit_FoV):
        """
        Single-pass teacher extraction: computes BOTH the full panoramic descriptor
        and the shifted-and-cropped FoV descriptor in a single forward pass of img1.
        """
        if self.is_vit:
            tokens1 = self.model.forward_features(img1)
            full_features1 = self.model.forward_head(tokens1)

            B, _, H_img, W_img = img1.shape
            patch_h, patch_w = self.model.patch_embed.patch_size
            H_p, W_p = H_img // patch_h, W_img // patch_w
            prefix = getattr(self.model, 'num_prefix_tokens', 1)

            patch_tokens = tokens1[:, prefix:, :]
            D = patch_tokens.shape[-1]
            feature_map = patch_tokens.transpose(1, 2).reshape(B, D, H_p, W_p)

            cols = torch.arange(W_p, device=img1.device)
            final_width = max(1, int(round(W_p * limit_FoV / 360.0)))
            feature_map_crop = torch.empty(B, D, H_p, final_width, device=img1.device, dtype=feature_map.dtype)

            for i in range(B):
                noise_pred_col = (noise_pred[i, :] * W_p).to(torch.int64)
                shifted_cols = ((cols - noise_pred_col) % W_p)[:final_width]
                feature_map_crop[i] = feature_map[i, :, :, shifted_cols]

            fov_features1 = feature_map_crop.mean(dim=(2, 3))
            return full_features1, fov_features1
        else:
            feature_map = self.model.stem(img1)
            feature_map = self.model.stages[:4](feature_map)
            full_features1 = self.model.head(feature_map)

            B, C, H, W = feature_map.shape
            a = torch.arange(W, device=img1.device)
            final_width = max(1, int(W * limit_FoV / 360))
            feature_map_crop = torch.empty(B, C, H, final_width, device=img1.device, dtype=feature_map.dtype)

            for i in range(B):
                noise_pred_pixel = (noise_pred[i, :] * W).to(torch.int64)
                feature_map_crop[i, :, :, :] = feature_map[i, :, :, ((a - noise_pred_pixel) % W)[:final_width]]

            fov_features1 = self.model.head(feature_map_crop)
            return full_features1, fov_features1

    def forward(self, img1, img2=None, mode=None, noise_pred=None, limit_FoV=None):
        if img2 is not None:
            if self.is_vit:
                tokens1 = self.model.forward_features(img1)
                if noise_pred is not None:
                    B, _, H_img, W_img = img1.shape
                    patch_h, patch_w = self.model.patch_embed.patch_size
                    H_p, W_p = H_img // patch_h, W_img // patch_w
                    prefix = getattr(self.model, 'num_prefix_tokens', 1)

                    patch_tokens = tokens1[:, prefix:, :]
                    D = patch_tokens.shape[-1]
                    feature_map = patch_tokens.transpose(1, 2).reshape(B, D, H_p, W_p)

                    cols = torch.arange(W_p, device=img1.device)
                    final_width = max(1, int(round(W_p * limit_FoV / 360.0)))
                    feature_map_crop = torch.empty(B, D, H_p, final_width, device=img1.device, dtype=feature_map.dtype)

                    for i in range(B):
                        noise_pred_col = (noise_pred[i, :] * W_p).to(torch.int64)
                        shifted_cols = ((cols - noise_pred_col) % W_p)[:final_width]
                        feature_map_crop[i] = feature_map[i, :, :, shifted_cols]

                    image_features1 = feature_map_crop.mean(dim=(2, 3))
                else:
                    image_features1 = self.model.forward_head(tokens1)
            else:
                feature_map = self.model.stem(img1)
                feature_map = self.model.stages[:4](feature_map)
                if noise_pred is not None:
                    B, C, H, W = feature_map.shape
                    a = torch.arange(W, device=img1.device)
                    final_width = max(1, int(W * limit_FoV / 360))
                    feature_map_crop = torch.empty(B, C, H, final_width, device=img1.device, dtype=feature_map.dtype)

                    for i in range(B):
                        noise_pred_pixel = (noise_pred[i, :] * W).to(torch.int64)
                        feature_map_crop[i, :, :, :] = feature_map[i, :, :, ((a - noise_pred_pixel) % W)[:final_width]]

                    image_features1 = self.model.head(feature_map_crop)
                else:
                    image_features1 = self.model.head(feature_map)

            image_features2 = self.model(img2)
            return image_features1, image_features2
        else:
            return self.model(img1)


class TimmModel_Contin_Share(nn.Module):
    """
    Student Model for Stage I (Learn: 360 unknown orientation -> 180 -> 70 FoV).
    Supports Full Fine-Tuning and LoRA on attention projections (Q2).
    """

    def __init__(self,
                 model_name,
                 pretrained=True,
                 img_size=378,
                 continue_learn=None,
                 use_lora=False,
                 lora_r=16,
                 lora_alpha=32.0):

        super(TimmModel_Contin_Share, self).__init__()

        self.img_size = img_size
        self.model_name = model_name
        self.continue_learn = continue_learn
        self.use_lora = use_lora
        self.model = _create_backbone(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        if continue_learn:
            self.model = init_weight_share(self.model, continue_learn, lora_alpha=lora_alpha)

        self.embed_dim = getattr(self.model, 'num_features', 768)

        if continue_learn:
            d = self.embed_dim
            self.predict_model = nn.Sequential(
                nn.Linear(d, d // 4),
                nn.GELU(),
                nn.Linear(d // 4, d // 16),
                nn.GELU(),
                nn.Linear(d // 16, 1),
                nn.Sigmoid()
            )
            for layer in self.predict_model:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight.data, gain=1)
                    nn.init.constant_(layer.bias.data, 0)

        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_config(self):
        data_config = timm.data.resolve_model_data_config(self.model)
        return data_config

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)
        for m in self.modules():
            if isinstance(m, LastExpert):
                m.set_grad_checkpointing(enable)

    def forward(self, img1, img2=None, teacher=None, mode=None):
        if img2 is not None:
            image_features1 = self.model(img1)

            if self.continue_learn and teacher is not None:
                q_feature = F.normalize(image_features1, dim=-1)
                r_feature = F.normalize(teacher, dim=-1)
                score = q_feature @ r_feature.T
                mix_feature = image_features1 + score @ teacher
                noise_pred = self.predict_model(mix_feature)
            else:
                noise_pred = None

            image_features2 = self.model(img2)
            return image_features1, image_features2, noise_pred
        else:
            return self.model(img1)


class TimmModel_Review_Share(nn.Module):
    """
    Stage II (Review) Multi-Expert Model:
    - Shared patch embedding and first (12 - k) transformer blocks (frozen during Review, as in HCL-Geo).
    - Four FoV-specific experts (360_know, 360, 180, 70), each formed by the last k transformer blocks + final norm.
    - Task classifier on the shared CLS token weighting the four experts.
    """

    def __init__(self,
                 model_name,
                 pretrained=True,
                 img_size=378,
                 continue_learn=None,
                 num_expert_blocks=1,
                 use_lora=False,
                 lora_r=16,
                 lora_alpha=32.0):

        super(TimmModel_Review_Share, self).__init__()

        self.img_size = img_size
        self.model_name = model_name
        self.is_vit = ("vit" in model_name or "dinov2" in model_name)
        self.num_expert_blocks = num_expert_blocks
        self.use_lora = use_lora

        self.model = _create_backbone(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        if continue_learn:
            self.model = init_weight_share(self.model, continue_learn, lora_alpha=lora_alpha)

        # In original HCL-Geo Stage II Review, the shared trunk (bk_model) remains trainable in full fine-tuning,
        # while in LoRA mode only LoRA adapters and normalization layers are trainable.
        for name, p in self.model.named_parameters():
            if use_lora:
                p.requires_grad = ("lora_A" in name or "lora_B" in name or "norm" in name)
            else:
                p.requires_grad = True
        if self.is_vit:
            # The last k blocks of self.model are replaced by the 4 experts in forward(), so freeze unused tail on self.model
            for blk in self.model.blocks[-self.num_expert_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = False
            for p in self.model.norm.parameters():
                p.requires_grad = False

        self.embed_dim = getattr(self.model, 'num_features', 768)
        d = self.embed_dim

        if not self.is_vit:
            self.bk_model = nn.Sequential(
                self.model.stem,
                self.model.stages[:3],
                self.model.stages[3].downsample,
                self.model.stages[3].blocks[:2]
            )

        # Automatically resolve task-specific Stage I checkpoints (teacher, 360, 180, 70) if present in parent dir
        ckpt_70 = continue_learn
        ckpt_180 = continue_learn
        ckpt_360 = continue_learn
        ckpt_teacher = continue_learn
        if continue_learn:
            stage1_root = os.path.dirname(os.path.dirname(os.path.abspath(continue_learn)))
            cand_teacher = os.path.join(stage1_root, 'teacher', 'best_model.pth')
            cand_360 = os.path.join(stage1_root, '360', 'best_model.pth')
            cand_180 = os.path.join(stage1_root, '180', 'best_model.pth')
            if os.path.exists(cand_teacher):
                ckpt_teacher = cand_teacher
            if os.path.exists(cand_360):
                ckpt_360 = cand_360
            if os.path.exists(cand_180):
                ckpt_180 = cand_180

        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.last_expert_70 = LastExpert(
            model_name=model_name, continue_learn=ckpt_70, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.last_expert_180 = LastExpert(
            model_name=model_name, continue_learn=ckpt_180, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.last_expert_360 = LastExpert(
            model_name=model_name, continue_learn=ckpt_360, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.last_expert_360_know = LastExpert(
            model_name=model_name, continue_learn=ckpt_teacher, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        classifier_head = LastExpert(
            model_name=model_name, continue_learn=ckpt_70, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )

        self.classifier = nn.Sequential(
            classifier_head,
            nn.Linear(d, d // 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d // 4, d // 16),
            nn.GELU(),
            nn.Linear(d // 16, 4),
            nn.Softmax(dim=-1),
        )

    def _shared_forward(self, img):
        if self.is_vit:
            x = self.model.patch_embed(img)
            x = self.model._pos_embed(x)
            x = self.model.patch_drop(x)
            x = self.model.norm_pre(x)
            for blk in self.model.blocks[:-self.num_expert_blocks]:
                if getattr(self.model, 'grad_checkpointing', False) and self.training:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            return x
        return self.bk_model(img)

    def get_config(self):
        data_config = timm.data.resolve_model_data_config(self.model)
        return data_config

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)
        for m in self.modules():
            if isinstance(m, LastExpert):
                m.set_grad_checkpointing(enable)

    def forward(self, img1, img2=None, mode=None, limit_Fov=360, mix_input=0):
        if img2 is not None:
            image_features1 = self._shared_forward(img1)
            image_features_class = self.classifier(image_features1)
            image_features1_360_know = self.last_expert_360_know(image_features1)
            image_features1_360 = self.last_expert_360(image_features1)
            image_features1_180 = self.last_expert_180(image_features1)
            image_features1_70 = self.last_expert_70(image_features1)
            image_features1 = (
                image_features1_360_know * image_features_class[:, 0].unsqueeze(1)
                + image_features1_360 * image_features_class[:, 1].unsqueeze(1)
                + image_features1_180 * image_features_class[:, 2].unsqueeze(1)
                + image_features1_70 * image_features_class[:, 3].unsqueeze(1)
            )

            image_features2 = self._shared_forward(img2)
            image_features2_360_know = self.last_expert_360_know(image_features2)
            image_features2_360 = self.last_expert_360(image_features2)
            image_features2_180 = self.last_expert_180(image_features2)
            image_features2_70 = self.last_expert_70(image_features2)
            image_features2 = (image_features2_360_know + image_features2_360 + image_features2_180 + image_features2_70) / 4.0

            return image_features1, image_features2, image_features_class
        else:
            if mode:
                image_features1 = self._shared_forward(img1)
                image_features_class = self.classifier(image_features1)
                image_features1_360_know = self.last_expert_360_know(image_features1)
                image_features1_360 = self.last_expert_360(image_features1)
                image_features1_180 = self.last_expert_180(image_features1)
                image_features1_70 = self.last_expert_70(image_features1)
                image_features1 = (
                    image_features1_360_know * image_features_class[:, 0].unsqueeze(1)
                    + image_features1_360 * image_features_class[:, 1].unsqueeze(1)
                    + image_features1_180 * image_features_class[:, 2].unsqueeze(1)
                    + image_features1_70 * image_features_class[:, 3].unsqueeze(1)
                )
                return image_features1
            else:
                image_features2 = self._shared_forward(img1)
                image_features2_360_know = self.last_expert_360_know(image_features2)
                image_features2_360 = self.last_expert_360(image_features2)
                image_features2_180 = self.last_expert_180(image_features2)
                image_features2_70 = self.last_expert_70(image_features2)
                image_features2 = (image_features2_360_know + image_features2_360 + image_features2_180 + image_features2_70) / 4.0
                return image_features2


class TimmModel_Review_Share_3G1S(nn.Module):
    """
    Stage II Review (3 Ground FoV Experts + 1 Shared Satellite Expert):
    - Shared trunk: blocks[:-k] initialized from Stage I 70 model (unused tail removed).
    - Ground path: 3 FoV experts (360, 180, 70) weighted by a 3-class softmax router (raw logits output).
    - Satellite path: 1 shared expert initialized from the 70 expert's block with its own LoRA adapters.
    """

    def __init__(self,
                 model_name,
                 pretrained=True,
                 img_size=378,
                 continue_learn=None,
                 num_expert_blocks=1,
                 use_lora=False,
                 lora_r=16,
                 lora_alpha=32.0):
        super().__init__()
        self.img_size = img_size
        self.model_name = model_name
        self.is_vit = ("vit" in model_name or "dinov2" in model_name)
        self.num_expert_blocks = num_expert_blocks
        self.use_lora = use_lora

        if not self.is_vit:
            raise ValueError("TimmModel_Review_Share_3G1S currently supports ViT/DINOv2 backbones only.")

        self.model = _create_backbone(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        if continue_learn:
            self.model = init_weight_share(self.model, continue_learn, lora_alpha=lora_alpha)

        # Remove unused tail blocks and final norm (handled inside each LastExpert)
        del self.model.blocks[-self.num_expert_blocks:]
        if hasattr(self.model, 'norm'):
            del self.model.norm
        if hasattr(self.model, 'fc_norm'):
            del self.model.fc_norm

        for name, p in self.model.named_parameters():
            if use_lora:
                p.requires_grad = ("lora_A" in name or "lora_B" in name or "norm" in name)
            else:
                p.requires_grad = True

        self.embed_dim = getattr(self.model, 'num_features', 768)
        d = self.embed_dim

        ckpt_70 = continue_learn
        ckpt_180 = continue_learn
        ckpt_360 = continue_learn
        if continue_learn:
            stage1_root = os.path.dirname(os.path.dirname(os.path.abspath(continue_learn)))
            cand_360 = os.path.join(stage1_root, '360', 'best_model.pth')
            cand_180 = os.path.join(stage1_root, '180', 'best_model.pth')
            if os.path.exists(cand_360):
                ckpt_360 = cand_360
            if os.path.exists(cand_180):
                ckpt_180 = cand_180

        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.last_expert_360 = LastExpert(
            model_name=model_name, continue_learn=ckpt_360, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.last_expert_180 = LastExpert(
            model_name=model_name, continue_learn=ckpt_180, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.last_expert_70 = LastExpert(
            model_name=model_name, continue_learn=ckpt_70, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.sat_expert = LastExpert(
            model_name=model_name, continue_learn=ckpt_70, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        classifier_head = LastExpert(
            model_name=model_name, continue_learn=ckpt_70, num_expert_blocks=num_expert_blocks,
            use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha
        )
        self.classifier = nn.Sequential(
            classifier_head,
            nn.Linear(d, d // 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d // 4, d // 16),
            nn.GELU(),
            nn.Linear(d // 16, 3),
        )

    def _shared_forward(self, img):
        x = self.model.patch_embed(img)
        x = self.model._pos_embed(x)
        x = self.model.patch_drop(x)
        x = self.model.norm_pre(x)
        for blk in self.model.blocks:
            if getattr(self.model, 'grad_checkpointing', False) and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def get_config(self):
        return timm.data.resolve_model_data_config(self.model)

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)
        for m in self.modules():
            if isinstance(m, LastExpert):
                m.set_grad_checkpointing(enable)

    def _forward_ground(self, img1):
        x = self._shared_forward(img1)
        logits_class = self.classifier(x)
        probs = F.softmax(logits_class, dim=-1)
        f_360 = self.last_expert_360(x)
        f_180 = self.last_expert_180(x)
        f_70 = self.last_expert_70(x)
        feat = f_360 * probs[:, 0:1] + f_180 * probs[:, 1:2] + f_70 * probs[:, 2:3]
        return feat, logits_class

    def _forward_sat(self, img2):
        x = self._shared_forward(img2)
        return self.sat_expert(x)

    def forward(self, img1, img2=None, mode=None, limit_Fov=360, mix_input=0):
        if img2 is not None:
            feat1, logits_class = self._forward_ground(img1)
            feat2 = self._forward_sat(img2)
            return feat1, feat2, logits_class
        if mode:
            feat1, _ = self._forward_ground(img1)
            return feat1
        return self._forward_sat(img1)
