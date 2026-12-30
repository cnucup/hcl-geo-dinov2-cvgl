import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) wrapper for nn.Linear layers (e.g., ViT attention qkv and proj).
    Computes: y = W_0 x + (alpha / r) * B(A(x))
    """

    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Freeze original pretrained weights
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Low-rank adaptation matrices
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = (self.lora_dropout(x) @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T) * self.scaling
        return base_out + lora_out


def apply_lora_to_vit(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.0, target_modules=("qkv", "proj")):
    """
    Injects LoRALinear into all attention projection layers (qkv, proj) of a timm VisionTransformer
    and freezes all non-LoRA backbone parameters.
    """
    # First freeze all backbone parameters
    for param in model.parameters():
        param.requires_grad = False

    # Inject LoRA into transformer blocks' attention projections
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            if hasattr(blk, "attn"):
                for attr in target_modules:
                    if hasattr(blk.attn, attr):
                        orig_layer = getattr(blk.attn, attr)
                        if isinstance(orig_layer, nn.Linear):
                            setattr(blk.attn, attr, LoRALinear(orig_layer, r=r, alpha=alpha, dropout=dropout))
                        elif isinstance(orig_layer, LoRALinear):
                            orig_layer.lora_A.requires_grad = True
                            orig_layer.lora_B.requires_grad = True

    return model


def mark_only_lora_and_heads_trainable(full_model: nn.Module):
    """
    Ensures that when LoRA is active on the wrapper model (TimmModel, TimmModel_Contin_Share,
    TimmModel_Review_Share), only LoRA parameters, logit_scale, orientation MLP (predict_model),
    and review classifier/experts are trainable.
    """
    for name, param in full_model.named_parameters():
        if (
            "lora_A" in name
            or "lora_B" in name
            or "logit_scale" in name
            or "predict_model" in name
            or "classifier" in name
        ):
            param.requires_grad = True
        else:
            param.requires_grad = False
