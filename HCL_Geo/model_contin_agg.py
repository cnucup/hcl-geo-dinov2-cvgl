"""
Additive Stage I models supporting [CLS] + patch-token aggregation (CLS || Signed-GeM / CLS || Mean)
while leaving model_expert_share_360_180_70.py completely untouched.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_expert_share_360_180_70 import TimmModel_Contin_Share, TimmModel_Share
from .model_review_agg import TokenAggregator


class TimmModel_Share_Agg(TimmModel_Share):
    """
    Frozen Stage I Teacher supporting 1536-d patch-aligned teacher distillation targets:
      - full_features1 (768-d): [CLS] for student's orientation MLP (predict_model)
      - fov_features1  (1536-d for cls_*): [L2(crop_mean) || L2(crop_pool)] so both halves of
        the student descriptor are distilled from the exact FoV-cropped teacher patch tokens.
    """

    def __init__(self, *args, pool_mode="cls_gem", **kwargs):
        super().__init__(*args, **kwargs)
        self.pool_mode = pool_mode

    def forward_query_and_fov(self, img1, noise_pred, limit_FoV, teacher_gem_p=1.5):
        if not self.is_vit or self.pool_mode == "cls":
            return super().forward_query_and_fov(img1, noise_pred, limit_FoV)

        tokens1 = self.model.forward_features(img1)
        full_features1 = self.model.forward_head(tokens1)

        B, _, H_img, W_img = img1.shape
        patch_h, patch_w = self.model.patch_embed.patch_size
        H_p, W_p = H_img // patch_h, W_img // patch_w
        prefix = getattr(self.model, "num_prefix_tokens", 1)

        patch_tokens = tokens1[:, prefix:, :]
        D = patch_tokens.shape[-1]
        feature_map = patch_tokens.transpose(1, 2).reshape(B, D, H_p, W_p)

        cols = torch.arange(W_p, device=img1.device)
        final_width = max(1, int(round(W_p * limit_FoV / 360.0)))
        crop_map = torch.empty(B, D, H_p, final_width, device=img1.device, dtype=feature_map.dtype)
        for i in range(B):
            noise_pred_col = (noise_pred[i, :] * W_p).to(torch.int64)
            shifted_cols = ((cols - noise_pred_col) % W_p)[:final_width]
            crop_map[i] = feature_map[i, :, :, shifted_cols]

        crop_flat = crop_map.flatten(2).transpose(1, 2)  # (B, H_p * final_width, D)
        crop_mean = crop_flat.float().mean(dim=1).to(tokens1.dtype)

        if self.pool_mode == "cls_mean":
            crop_pool = crop_mean
        else:
            p = float(max(1.0, min(6.0, float(teacher_gem_p))))
            x_f = crop_flat.float()
            m = (x_f.sign() * x_f.abs().clamp(min=1e-6).pow(p)).mean(dim=1)
            crop_pool = (m.sign() * m.abs().clamp(min=1e-6).pow(1.0 / p)).to(tokens1.dtype)

        if self.pool_mode == "gem":
            fov_features1 = F.normalize(crop_pool, dim=-1)
        else:
            fov_features1 = torch.cat(
                [F.normalize(crop_mean, dim=-1), F.normalize(crop_pool, dim=-1)],
                dim=-1,
            )
        return full_features1, fov_features1


class TimmModel_Contin_Share_Agg(TimmModel_Contin_Share):
    """
    Stage I Student supporting [CLS] + patch-token aggregation (CLS || Signed-GeM or CLS || Mean)
    while keeping predict_model (orientation head) on the 768-d [CLS] token.
    """

    def __init__(
        self,
        model_name,
        pretrained=True,
        img_size=378,
        continue_learn=None,
        use_lora=False,
        lora_r=16,
        lora_alpha=32.0,
        pool_mode="cls_gem",
        gem_p_init=1.5,
        proj_dim=0,
    ):
        super().__init__(
            model_name=model_name,
            pretrained=pretrained,
            img_size=img_size,
            continue_learn=continue_learn,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        self.is_vit = ("vit" in model_name or "dinov2" in model_name)
        prefix = getattr(self.model, "num_prefix_tokens", 1) if self.is_vit else 0
        self.pool_mode = pool_mode
        self.aggregator = TokenAggregator(
            embed_dim=self.embed_dim,
            num_prefix_tokens=prefix,
            pool_mode=pool_mode,
            gem_p_init=gem_p_init,
            proj_dim=proj_dim,
        )

    def _encode_tokens_and_cls(self, img):
        if not self.is_vit or self.pool_mode == "cls":
            feat = self.model(img)
            return feat, feat
        tokens = self.model.forward_features(img)
        cls_feat = self.model.forward_head(tokens)
        agg_feat = self.aggregator(tokens, fc_norm=getattr(self.model, "fc_norm", None))
        return agg_feat, cls_feat

    def forward(self, img1, img2=None, teacher=None, mode=None):
        if img2 is not None:
            image_features1, cls1 = self._encode_tokens_and_cls(img1)
            if self.continue_learn and teacher is not None:
                q_feature = F.normalize(cls1, dim=-1)
                r_feature = F.normalize(teacher, dim=-1)
                score = q_feature @ r_feature.T
                mix_feature = cls1 + score @ teacher
                noise_pred = self.predict_model(mix_feature)
            else:
                noise_pred = None

            image_features2, _ = self._encode_tokens_and_cls(img2)
            return image_features1, image_features2, noise_pred

        feat, _ = self._encode_tokens_and_cls(img1)
        return feat
