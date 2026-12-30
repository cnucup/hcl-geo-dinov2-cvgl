"""
Additive Stage II Review model extension supporting [CLS] + patch-token aggregation
(mean pooling or signed GeM pooling) without modifying existing repository files.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_expert_share_360_180_70 import TimmModel_Review_Share


class TokenAggregator(nn.Module):
    """
    Aggregates transformer output tokens (B, N_prefix + N_patches, D) into a retrieval descriptor.

    Modes:
      - 'cls'      : [CLS] only (D)
      - 'cls_mean' : [L2(CLS) || L2(Mean(patches))] (2D, or proj_dim if > 0)
      - 'cls_gem'  : [L2(CLS) || L2(SignedGeM(patches))] (2D, or proj_dim if > 0)
      - 'gem'      : L2(SignedGeM(patches)) only (D, or proj_dim if > 0)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_prefix_tokens: int = 1,
        pool_mode: str = "cls_gem",
        gem_p_init: float = 1.5,
        proj_dim: int = 0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.pool_mode = pool_mode
        self.proj_dim = proj_dim

        if pool_mode in ("cls_gem", "gem"):
            self.gem_p = nn.Parameter(torch.tensor(float(gem_p_init)))
        else:
            self.gem_p = None

        in_dim = embed_dim * 2 if pool_mode in ("cls_mean", "cls_gem") else embed_dim
        if proj_dim and proj_dim > 0:
            self.proj = nn.Linear(in_dim, proj_dim)
            self.out_dim = proj_dim
        else:
            self.proj = None
            self.out_dim = in_dim

    def _signed_gem(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Signed generalized mean pooling computed in FP32 so zero-mean LayerNorm ViT tokens
        preserve negative coordinates and remain numerically safe under FP16 autocast.
        At p = 1.0, reduces identically to patch_tokens.mean(dim=1).
        """
        x_f = patch_tokens.float()
        p = self.gem_p.float().clamp(min=1.0, max=6.0)
        mean_signed_pow = (x_f.sign() * x_f.abs().clamp(min=1e-6).pow(p)).mean(dim=1)
        out_f = mean_signed_pow.sign() * mean_signed_pow.abs().clamp(min=1e-6).pow(1.0 / p)
        return out_f.to(patch_tokens.dtype)

    def forward(self, tokens: torch.Tensor, fc_norm: nn.Module = None) -> torch.Tensor:
        cls_tok = tokens[:, 0]
        if fc_norm is not None:
            cls_tok = fc_norm(cls_tok)

        if self.pool_mode == "cls":
            feat = cls_tok
        else:
            patch_tokens = tokens[:, self.num_prefix_tokens:, :]
            if self.pool_mode == "cls_mean":
                patch_vec = patch_tokens.float().mean(dim=1).to(tokens.dtype)
                feat = torch.cat(
                    [F.normalize(cls_tok, dim=-1), F.normalize(patch_vec, dim=-1)],
                    dim=-1,
                )
            elif self.pool_mode == "cls_gem":
                patch_vec = self._signed_gem(patch_tokens)
                feat = torch.cat(
                    [F.normalize(cls_tok, dim=-1), F.normalize(patch_vec, dim=-1)],
                    dim=-1,
                )
            elif self.pool_mode == "gem":
                patch_vec = self._signed_gem(patch_tokens)
                feat = F.normalize(patch_vec, dim=-1)
            else:
                raise ValueError(f"Unsupported pool_mode: {self.pool_mode}")

        if self.proj is not None:
            feat = self.proj(feat)
        return feat


class TimmModel_Review_Share_Agg(TimmModel_Review_Share):
    """
    Stage II Review model extending TimmModel_Review_Share with shared post-expert token pooling.
    The router classifier stays strictly on the 768-d [CLS] token.
    """

    def __init__(
        self,
        model_name,
        pretrained=True,
        img_size=378,
        continue_learn=None,
        num_expert_blocks=1,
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
            num_expert_blocks=num_expert_blocks,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        prefix = getattr(self.model, "num_prefix_tokens", 1) if self.is_vit else 0
        self.pool_mode = pool_mode
        self.aggregator = TokenAggregator(
            embed_dim=self.embed_dim,
            num_prefix_tokens=prefix,
            pool_mode=pool_mode,
            gem_p_init=gem_p_init,
            proj_dim=proj_dim,
        )

    def _run_expert_agg(self, expert, shared_tokens: torch.Tensor) -> torch.Tensor:
        if not self.is_vit:
            return expert(shared_tokens)
        x = shared_tokens
        for blk in expert.blocks:
            if getattr(expert, "grad_checkpointing", False) and expert.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = expert.norm(x)
        return self.aggregator(x, fc_norm=expert.fc_norm)

    def forward(self, img1, img2=None, mode=None, limit_Fov=360, mix_input=0):
        if img2 is not None:
            image_features1 = self._shared_forward(img1)
            image_features_class = self.classifier(image_features1)
            f1_know = self._run_expert_agg(self.last_expert_360_know, image_features1)
            f1_360 = self._run_expert_agg(self.last_expert_360, image_features1)
            f1_180 = self._run_expert_agg(self.last_expert_180, image_features1)
            f1_70 = self._run_expert_agg(self.last_expert_70, image_features1)
            feat1 = (
                f1_know * image_features_class[:, 0].unsqueeze(1)
                + f1_360 * image_features_class[:, 1].unsqueeze(1)
                + f1_180 * image_features_class[:, 2].unsqueeze(1)
                + f1_70 * image_features_class[:, 3].unsqueeze(1)
            )

            image_features2 = self._shared_forward(img2)
            f2_know = self._run_expert_agg(self.last_expert_360_know, image_features2)
            f2_360 = self._run_expert_agg(self.last_expert_360, image_features2)
            f2_180 = self._run_expert_agg(self.last_expert_180, image_features2)
            f2_70 = self._run_expert_agg(self.last_expert_70, image_features2)
            feat2 = (f2_know + f2_360 + f2_180 + f2_70) / 4.0

            return feat1, feat2, image_features_class

        if mode:
            image_features1 = self._shared_forward(img1)
            image_features_class = self.classifier(image_features1)
            f1_know = self._run_expert_agg(self.last_expert_360_know, image_features1)
            f1_360 = self._run_expert_agg(self.last_expert_360, image_features1)
            f1_180 = self._run_expert_agg(self.last_expert_180, image_features1)
            f1_70 = self._run_expert_agg(self.last_expert_70, image_features1)
            return (
                f1_know * image_features_class[:, 0].unsqueeze(1)
                + f1_360 * image_features_class[:, 1].unsqueeze(1)
                + f1_180 * image_features_class[:, 2].unsqueeze(1)
                + f1_70 * image_features_class[:, 3].unsqueeze(1)
            )

        image_features2 = self._shared_forward(img1)
        f2_know = self._run_expert_agg(self.last_expert_360_know, image_features2)
        f2_360 = self._run_expert_agg(self.last_expert_360, image_features2)
        f2_180 = self._run_expert_agg(self.last_expert_180, image_features2)
        f2_70 = self._run_expert_agg(self.last_expert_70, image_features2)
        return (f2_know + f2_360 + f2_180 + f2_70) / 4.0
