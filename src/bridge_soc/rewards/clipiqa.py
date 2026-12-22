"""Differentiable PyIQA 0.1.13 CLIP-IQA reward."""
import torch
from torch import nn


class CLIPIQAReward(nn.Module):
    def __init__(self, device):
        super().__init__()
        from pyiqa.archs.clipiqa_arch import CLIPIQA

        model = CLIPIQA()
        self.clip = model.clip_model[0].to(device).eval().requires_grad_(False)
        self.register_buffer("mean", model.default_mean.to(device))
        self.register_buffer("std", model.default_std.to(device))
        with torch.no_grad():
            text = self.clip.encode_text(model.prompt_pairs.to(device))
        self.register_buffer("text", torch.nn.functional.normalize(text, dim=-1))

    def components(self, images):
        inputs = ((images + 1) / 2 - self.mean) / self.std
        image_features = self.clip.encode_image(inputs, pos_embedding=False)
        image_features = torch.nn.functional.normalize(image_features, dim=-1)
        logits = self.clip.logit_scale.exp() * (image_features @ self.text.T)
        return logits.reshape(len(images), -1, 2).softmax(dim=-1)[..., 0]

    def forward(self, images, batch):
        return self.components(images).mean(dim=-1)
