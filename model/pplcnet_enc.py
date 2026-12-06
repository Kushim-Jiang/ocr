"""PPLCNetV4 encoder (PaddleOCR rec_lcnetv4 port) as a drop-in memory encoder.

The IDS branch of GlyphStudio uses this backbone at 128×128; it is the strongest
reader we have access to without touching WS2024.  The module keeps the same
``(B, N, out_dim)`` contract as ``TimmViTEncoder`` so every decoder/evaluator
works unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_GS_VENDOR = Path(__file__).resolve().parent.parent / "temp" / "gs" / "glyphstudio" / "vendor"
sys.path.insert(0, str(_GS_VENDOR))

from backbone_torch import PPLCNetV4Medium  # noqa: E402


class PPEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, img_size: int = 128, drop: float = 0.0):
        super().__init__()
        self.backbone = PPLCNetV4Medium(fused=True)
        self.proj = nn.Conv2d(768, out_dim, 1)
        self.row_pos = nn.Embedding(64, out_dim // 2)
        self.col_pos = nn.Embedding(128, out_dim // 2)
        self.visual_norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(drop)
        self.depths = (1,)
        self.out_grid = (img_size // 16, img_size // 4)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        z = self.backbone(x)
        z = self.proj(z)
        b, c, h, w = z.shape
        rp = self.row_pos(torch.arange(h, device=z.device))[:, None, :].expand(h, w, -1)
        cp = self.col_pos(torch.arange(w, device=z.device))[None, :, :].expand(h, w, -1)
        pos = torch.cat([rp, cp], -1).reshape(h * w, c)
        z = z.flatten(2).transpose(1, 2) + pos
        return self.drop(self.visual_norm(z))
