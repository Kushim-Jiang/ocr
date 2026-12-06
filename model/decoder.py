"""
Transformer Decoder for autoregressive IDS sequence generation.

Input:   encoder memory  (B, N, D)   from ViTEncoder
         target tokens   (B, T)      shifted-right IDS token ids
Output:  logits          (B, T, V)   next-token predictions
"""

from __future__ import annotations

import torch
from torch import nn


class DecoderBlock(nn.Module):
    """Transformer decoder block with cross-attention."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        mem_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Self-attention with causal mask
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=self_mask)[0]
        # Cross-attention to encoder outputs.  ``mem_bias`` is an additive per-query
        # bias over memory tokens (B, T, N) -- used to tell the decoder which region of
        # the frame the token it is writing belongs to, without perturbing the token
        # embeddings (the additive-embedding form of the same idea measured negative).
        if mem_bias is None:
            x = x + self.cross_attn(self.norm2(x), memory, memory, need_weights=False)[0]
        else:
            h = self.cross_attn.num_heads
            bias = mem_bias.repeat_interleave(h, dim=0)
            x = x + self.cross_attn(self.norm2(x), memory, memory, attn_mask=bias,
                                    need_weights=False)[0]
        return x + self.mlp(self.norm3(x))


class TransformerDecoder(nn.Module):
    """Autoregressive Transformer decoder.

    Parameters
    ----------
    vocab_size : int
    embed_dim : int     (default 256)
    depth : int         (default 6)
    num_heads : int     (default 8)
    max_seq_len : int   (default 128)
    dropout : float     (default 0.1)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        embed_scale: float = 1.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.embed_scale = embed_scale

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        # Where in the frame the token being written belongs (model/ids_geom.py).  The
        # final projection starts at zero so that loading an existing checkpoint is
        # exact: the feature is learned from "no effect" rather than from noise.
        self.bbox_mlp = nn.Sequential(nn.Linear(4, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        nn.init.zeros_(self.bbox_mlp[-1].weight)
        nn.init.zeros_(self.bbox_mlp[-1].bias)
        # "embed" adds the box to the token embedding; "bias" instead penalises memory
        # tokens outside the box inside cross-attention (the stronger form).
        self.bbox_mode = "embed"
        self.bias_strength = 4.0
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([DecoderBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

        self._init_weights()
        # ...and then keep the geometry branch a no-op: `_init_weights` walks every
        # 2-D parameter, so zeroing before it would be undone by xavier.
        nn.init.zeros_(self.bbox_mlp[-1].weight)
        nn.init.zeros_(self.bbox_mlp[-1].bias)

    def _init_weights(self):
        for name, p in self.named_parameters():
            # pos_embed has its own (small) initialisation above; xavier would
            # overwrite it with values scaled for a 2-D fan-in/out.
            if name == "pos_embed":
                continue
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular causal mask (float('-inf') for forbidden positions)."""
        return torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        causal: bool = True,
        bbox: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass over *tokens* conditioned on *memory*.

        Parameters
        ----------
        tokens : (B, T)  token ids, shifted right when ``causal``
        memory : (B, N, D)  encoder output
        causal : bool
            ``True`` for autoregressive training and scoring.  ``False`` lets every
            position see the whole sequence, which is what a *corrector* needs: a
            left-to-right decoder cannot repair an early mistake because it has
            already committed, and measurement showed exactly that failure --
            1.0000 whole-sequence accuracy given the true prefix versus 0.7583 when
            generating freely.  A non-causal pass can see that the sequence is off
            and rewrite it.

        Returns
        -------
        logits : (B, T, vocab_size)
        """
        B, T = tokens.shape
        device = tokens.device

        # Token + position embeddings
        x = self.token_embed(tokens) * self.embed_scale  # (B, T, D)
        x = x + self.pos_embed[:, :T, :]
        mem_bias = None
        if bbox is not None:
            if self.bbox_mode == "bias":
                mem_bias = self.region_bias(bbox[:, :T, :], memory.shape[1])
            else:
                x = x + self.bbox_mlp(bbox[:, :T, :])
        x = self.dropout(x)

        mask = self._causal_mask(T, device) if causal else None

        for block in self.blocks:
            x = block(x, memory, self_mask=mask, mem_bias=mem_bias)

        x = self.norm(x)
        return self.lm_head(x)  # (B, T, V)

    def region_bias(self, bbox: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """Additive penalty per memory token for being outside the token's box.

        The memory is a square grid of ``n_tokens`` patches; a patch whose centre falls
        inside the box costs nothing and one outside costs ``-strength * distance`` (in
        frame units, so the penalty grows the further out it is).  This is the strong
        form of the layout hint: instead of adding coordinates to the token embedding,
        it tells cross-attention where *not* to look.
        """
        side = int(round(n_tokens ** 0.5))
        if side * side != n_tokens:
            return None
        grid = torch.arange(side, dtype=bbox.dtype, device=bbox.device)
        cx = ((grid + 0.5) / side).view(1, 1, side, 1).expand(bbox.shape[0], bbox.shape[1], side, side)
        cy = ((grid + 0.5) / side).view(1, 1, 1, side).expand_as(cx)
        x0 = bbox[:, :, 0:1].unsqueeze(-1)
        y0 = bbox[:, :, 1:2].unsqueeze(-1)
        w = bbox[:, :, 2:3].unsqueeze(-1)
        h = bbox[:, :, 3:4].unsqueeze(-1)
        dx = (x0 - cx).clamp(min=0) + (cx - (x0 + w)).clamp(min=0)
        dy = (y0 - cy).clamp(min=0) + (cy - (y0 + h)).clamp(min=0)
        out = -(dx + dy) * self.bias_strength
        return out.reshape(bbox.shape[0], bbox.shape[1], n_tokens)

    @torch.no_grad()
    def generate(
        self,
        memory: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation.

        Parameters
        ----------
        memory : (B, N, D)  encoder output
        bos_id, eos_id : int
        max_len : int | None

        Returns
        -------
        ids : (B, L)  generated token ids (not padded)
        """
        B = memory.shape[0]
        max_len = min(max_len or self.max_seq_len, self.max_seq_len)
        device = memory.device

        tokens = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for step in range(max_len - 1):
            T = tokens.shape[1]

            x = self.token_embed(tokens) * self.embed_scale + self.pos_embed[:, :T, :]
            mask = self._causal_mask(T, device)

            for block in self.blocks:
                x = block(x, memory, self_mask=mask)

            logits = self.lm_head(self.norm(x))  # (B, T, V)
            next_logits = logits[:, -1, :]  # (B, V)
            next_tok = next_logits.argmax(dim=-1).unsqueeze(1)  # (B, 1)
            # Keep finished rows parked on EOS so their positions stay valid
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)

            tokens = torch.cat([tokens, next_tok], dim=1)
            finished |= next_tok.squeeze(1) == eos_id
            if finished.all():
                break

        return tokens
