"""ViT encoder shared by driving and selection networks."""

from __future__ import annotations

import torch
import torch.nn as nn

from avp.common import D_FF, D_MODEL, IMG_H, IMG_W, N_HEADS, N_LAYERS, N_PATCH, PATCH, PHYS_DIM


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, D_MODEL, kernel_size=PATCH, stride=PATCH)
        self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        self.pos = nn.Parameter(torch.zeros(1, N_PATCH + 1, D_MODEL))
        self.phys = nn.Linear(PHYS_DIM, D_MODEL)
        layer = nn.TransformerEncoderLayer(
            D_MODEL,
            N_HEADS,
            D_FF,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="relu",
        )
        self.blocks = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, photo: torch.Tensor, physics: torch.Tensor) -> torch.Tensor:
        if photo.dtype == torch.uint8:
            photo = photo.float() / 255.0
        elif photo.max() > 1.5:
            photo = photo.float() / 255.0
        patches = self.patch(photo).flatten(2).transpose(1, 2)
        if patches.size(1) != N_PATCH:
            raise ValueError(f"Expected {N_PATCH} patches, got {patches.size(1)}; image shape must be {(3, IMG_H, IMG_W)}")
        cls = self.cls.expand(photo.size(0), -1, -1) + self.phys(physics).unsqueeze(1)
        return self.blocks(torch.cat([cls, patches], dim=1) + self.pos)
