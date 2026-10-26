"""
Combined IDS OCR model: ViT encoder + Transformer decoder.

Usage
-----
model = IDSOCRModel(tokenizer, img_size=64)
logits = model(images, target_tokens)              # training forward
tokens = model.generate(images, max_len=64)        # inference
"""

from __future__ import annotations

import torch
from torch import nn

from .encoder import SwinEncoder
from .decoder import TransformerDecoder


class IDSOCRModel(nn.Module):
    """Image → resolved IDS sequence generation model."""

    def __init__(
        self,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        img_size: int = 128,
        patch_size: int = 8,
        embed_dim: int = 256,
        enc_depth: int = 6,
        dec_depth: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        enc_stages: int | None = None,
    ):
        super().__init__()
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id

        self.encoder = SwinEncoder(
            img_size=img_size,
            in_chans=1,
            embed_dim=128,  # Swin base dim
            out_dim=embed_dim,
            drop=dropout,
            stages=enc_stages,
        )

        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            depth=dec_depth,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

    def forward(
        self,
        images: torch.Tensor,
        target_tokens: torch.Tensor,
        causal: bool = True,
    ) -> torch.Tensor:
        """Training forward pass.

        Parameters
        ----------
        images : (B, 1, H, W)
        target_tokens : (B, T)  shifted-right token ids (includes BOS, excludes final EOS)
        causal : bool  False for a non-causal correction pass over a full sequence

        Returns
        -------
        logits : (B, T, vocab_size)
        """
        memory = self.encoder(images)  # (B, N, D)
        return self.decoder(target_tokens, memory, causal=causal)  # (B, T, V)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int = 64,
    ) -> torch.Tensor:
        """Inference: generate IDS token ids for input images.

        Parameters
        ----------
        images : (B, 1, H, W)
        max_len : int

        Returns
        -------
        token_ids : (B, L)  each row ends with EOS
        """
        memory = self.encoder(images)
        return self.decoder.generate(memory, self.bos_id, self.eos_id, max_len=max_len)
