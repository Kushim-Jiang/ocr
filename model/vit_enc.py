"""A pretrained ViT encoder as a drop-in replacement for the Swin encoder.

Why this exists
---------------
`han2ids v0.5` (39.2 M params, `vit_small_patch16_224.augreg_in21k_ft_in1k`) reaches
`vs_char 0.7753` on the zero-shot Ext J holdout, while this repo's 8.1 M from-scratch
Swin reaches ~0.71 after the data work.  The two obvious differences are parameter
count and ImageNet-21k pretraining; this module buys the second one, and the first
comes with it (21.7 M).

It is a drop-in: it takes the same `(B, 1, H, W)` tensor in [-1, 1] that
`SwinEncoder` takes and returns `(B, N, out_dim)` memory, so `model.encoder(...)` --
and therefore every decoder, evaluator and benchmark -- does not change.

Three details decide whether this is a fair swap rather than a new task:

* **Grayscale.**  The pretrained patch embedding expects three channels.  The image
  is repeated to 3 and mapped back to the ImageNet normalisation the weights were
  trained with; feeding [-1, 1] straight in would be a silent 2x scale error.
* **Grid.**  ``img_size=224`` with ``patch_size=16`` gives 14x14 = 196 tokens, the
  same grid han2ids uses.  A different size would need pos-embed interpolation, which
  is available in timm but is not something to introduce on the last night.
* **Position.**  A ViT carries absolute position embeddings, so this encoder is
  *position-aware* by construction -- the property the Swin encoder only gets with
  ``--enc-pos``, and the reason its ``keeps`` is 0.78 rather than 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"


class TimmViTEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, img_size: int = 224, drop: float = 0.0,
                 name: str = DEFAULT_NAME):
        super().__init__()
        import timm

        self.vit = timm.create_model(name, pretrained=True, num_classes=0, img_size=img_size,
                                      dynamic_img_size=True)
        self.native = self.vit.embed_dim
        self.proj = nn.Linear(self.native, out_dim)
        self.drop = nn.Dropout(drop)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.depths = (len(self.vit.blocks),)
        # tools/train_gen.py prints and pool-maps the grid; the ViT grid is 14x14 at
        # 224 px with 16 px patches.  Kept as an attribute so every caller that
        # reads `encoder.out_grid` works unchanged.
        self.patch_size = self.vit.patch_embed.patch_size[0]
        side = img_size // self.patch_size
        self.out_grid = (side, side)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x + 1.0) * 0.5
        x = (x - self.mean) / self.std
        feats = self.vit.forward_features(x)[:, 1:]  # drop the CLS token
        return self.drop(self.proj(feats))
