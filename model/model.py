"""
Combined IDS OCR model: ViT encoder + Transformer decoder.

Usage
-----
model = IDSOCRModel(tokenizer, img_size=64)
logits = model(images, target_tokens)              # training forward
tokens = model.generate(images, max_len=64)        # inference
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .encoder import SwinEncoder
from .decoder import TransformerDecoder


def _resolve_depths(enc_depth: int | None, enc_depths: Sequence[int] | None) -> tuple[int, ...]:
    """Encoder block counts per stage.

    ``enc_depth`` used to be accepted and silently ignored -- the encoder always
    ran its built-in pyramid ``(2, 2, 6, 2)`` -- so every "``--enc-depth N``"
    experiment was comparing a model against itself.  It now means *blocks per
    stage*, and ``enc_depths`` sets the stages individually.  Leaving both unset
    keeps the historical pyramid, so older checkpoints still rebuild.
    """
    if enc_depths is not None:
        return tuple(int(d) for d in enc_depths)
    if enc_depth is not None:
        return (int(enc_depth),) * len(SwinEncoder.DEFAULT_DEPTHS)
    return SwinEncoder.DEFAULT_DEPTHS


def model_kwargs_from_checkpoint(ck: dict) -> dict:
    """Architecture kwargs recorded in a checkpoint's ``args``.

    Every tool that rebuilds a model from a checkpoint must go through this, so
    that a checkpoint always comes back as the model that produced it.
    """
    ca = ck.get("args") or {}
    return {
        "img_size": ca.get("image_size", 128),
        "patch_size": ca.get("patch_size", 4),
        "embed_dim": ca.get("embed_dim", 256),
        "enc_width": ca.get("enc_width", 128),
        "enc_depths": ca.get("enc_depths"),
        "dec_depth": ca.get("dec_depth", 6),
        "num_heads": ca.get("num_heads", 8),
        "max_seq_len": ca.get("max_seq_len", 96),
        "dropout": ca.get("dropout", 0.1),
        "enc_stages": ca.get("enc_stages"),
        "enc_window": ca.get("enc_window", 8),
        "enc_pos": ca.get("enc_pos", False),
        "enc_vit": ca.get("enc_vit", False),
        "enc_vit_name": ca.get("enc_vit_name") or ca.get("enc_vit_model", ""),
        "enc_pplcnet": ca.get("enc_pplcnet", False),
        "embed_scale": ca.get("embed_scale", 1.0),
    }


def load_generator_state(model, state: dict) -> None:
    """Load a generator checkpoint, tolerating parameters the checkpoint predates.

    ``decoder.bbox_mlp`` (the layout feature) was added after the models in
    ``temp/gen`` were trained; loading them strictly would fail on exactly those keys.
    Anything else missing, or any unexpected key, is still an error, so a genuinely
    incompatible checkpoint cannot slip through.
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    late = [k for k in missing if k.startswith("decoder.bbox_mlp.")]
    other = [k for k in missing if k not in late]
    if other or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={sorted(other)[:5]} unexpected={sorted(unexpected)[:5]}"
        )


class IDSOCRModel(nn.Module):
    """Image → resolved IDS sequence generation model."""

    def __init__(
        self,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        img_size: int = 128,
        patch_size: int = 4,
        embed_dim: int = 256,
        enc_width: int = 128,
        enc_depth: int | None = None,
        enc_depths: Sequence[int] | None = None,
        dec_depth: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        enc_stages: int | None = None,
        enc_window: int = 8,
        enc_pos: bool = False,
        enc_vit: bool = False,
        enc_vit_name: str = "",
        enc_pplcnet: bool = False,
        embed_scale: float = 1.0,
    ):
        super().__init__()
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id

        if enc_pplcnet:
            from model.pplcnet_enc import PPEncoder

            self.encoder = PPEncoder(out_dim=embed_dim, img_size=img_size, drop=dropout)
            self.enc_pos_effective = True
        elif enc_vit:
            # A pretrained ImageNet-21k ViT-S/16.  It carries its own absolute
            # position embeddings, so `enc_pos` is irrelevant here (and recorded as
            # True below so that any tool reading the checkpoint knows the model is
            # position-aware).
            from model.vit_enc import DEFAULT_NAME, TimmViTEncoder

            self.encoder = TimmViTEncoder(out_dim=embed_dim, img_size=img_size, drop=dropout,
                                          name=enc_vit_name or DEFAULT_NAME)
            self.enc_pos_effective = True
        else:
            self.encoder = SwinEncoder(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=1,
                embed_dim=enc_width,  # Swin base dim; was hard-coded at 128
                depths=_resolve_depths(enc_depth, enc_depths),
                out_dim=embed_dim,
                drop=dropout,
                stages=enc_stages,
                ws=enc_window,
                pos_embed=enc_pos,
            )
            self.enc_pos_effective = enc_pos
        self.enc_depths = self.encoder.depths

        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            depth=dec_depth,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            embed_scale=embed_scale,
        )
        # Set by the trainer/evaluator from the checkpoint: a model trained with the
        # layout feature must also be *decoded* with it, or the decoder sees a
        # distribution it was never trained on.
        self.uses_bbox = False

    def forward(
        self,
        images: torch.Tensor,
        target_tokens: torch.Tensor,
        causal: bool = True,
        bbox: torch.Tensor | None = None,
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
        return self.decoder(target_tokens, memory, causal=causal, bbox=bbox)  # (B, T, V)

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
