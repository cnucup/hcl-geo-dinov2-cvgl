import os
import torch
import timm
import numpy as np
import torch.nn as nn
from einops import rearrange, repeat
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


class TimmModel(nn.Module):

    def __init__(self,
                 model_name,
                 pretrained=True,
                 img_size=378,
                 use_lora=False,
                 lora_r=16,
                 lora_alpha=32.0):

        super(TimmModel, self).__init__()

        self.img_size = img_size
        self.model_name = model_name
        self.use_lora = use_lora
        self.model = _create_backbone(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        self.embed_dim = getattr(self.model, 'num_features', 768)
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_config(self):
        data_config = timm.data.resolve_model_data_config(self.model)
        return data_config

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)

    def forward(self, img1, img2=None, mode=None):
        if img2 is not None:
            image_features1 = self.model(img1)
            image_features2 = self.model(img2)
            return image_features1, image_features2
        else:
            image_features = self.model(img1)
            return image_features
