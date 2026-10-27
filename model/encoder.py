"""
Swin Transformer encoder for CJK character images.

Input:   (B, 1, 128, 128)  grayscale
Output:  (B, 256, 256)     visual feature sequence (64 patches × 256 dim)
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class Mlp(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


def _win_part(x, ws):
    B, H, W, D = x.shape
    return x.view(B, H // ws, ws, W // ws, ws, D).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, D)


def _win_rev(x, ws, H, W):
    B = int(x.shape[0] // (H * W / ws / ws))
    return x.view(B, H // ws, W // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WAttn(nn.Module):
    def __init__(self, dim, ws, nh=8, drop=0.0):
        super().__init__()
        self.ws, self.nh = ws, nh
        self.scale = (dim // nh) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.rp = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, nh))
        nn.init.trunc_normal_(self.rp, std=0.02)
        ch = torch.arange(ws)
        cw = torch.arange(ws)
        coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[..., 0] += ws - 1
        rel[..., 1] += ws - 1
        rel[..., 0] *= 2 * ws - 1
        self.register_buffer("ri", rel.sum(-1).long())

    def forward(self, x, mask=None):
        B, N, D = x.shape  # B = nW * batch, N = ws*ws
        hd = D // self.nh
        qkv = self.qkv(x).reshape(B, N, 3, self.nh, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale + self.rp[self.ri].permute(2, 0, 1)[None, :, :, :]
        if mask is not None:
            attn = attn + mask[None, None, :, :]
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, D)
        return self.proj(self.drop(x))


class SwinBlock(nn.Module):
    def __init__(self, dim, ws, nh=8, shift=False, drop=0.0):
        super().__init__()
        self.shift, self.ws = shift, ws
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WAttn(dim, ws, nh, drop)
        self.mlp = Mlp(dim, drop)

    def forward(self, x, mask=None):
        B, H, W, D = x.shape
        sc = x
        x = self.n1(x)
        pr = (self.ws - W % self.ws) % self.ws
        pb = (self.ws - H % self.ws) % self.ws
        if pr or pb:
            x = F.pad(x, (0, 0, 0, pr, 0, pb))
        Hp, Wp = x.shape[1], x.shape[2]
        if self.shift:
            x = torch.roll(x, (-self.ws // 2, -self.ws // 2), (1, 2))
        xw = _win_part(x, self.ws).view(-1, self.ws * self.ws, D)
        x = _win_rev(self.attn(xw, mask if self.shift else None).view(-1, self.ws, self.ws, D), self.ws, Hp, Wp)
        if self.shift:
            x = torch.roll(x, (self.ws // 2, self.ws // 2), (1, 2))
        if pr or pb:
            x = x[:, :H, :W, :]
        x = sc + x
        return x + self.mlp(self.n2(x))


class PatchMerge(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim * 4)
        self.red = nn.Linear(dim * 4, dim * 2)

    def forward(self, x):
        B, H, W, D = x.shape
        return self.red(
            self.norm(
                x.view(B, H // 2, 2, W // 2, 2, D).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H // 2, W // 2, D * 4)
            )
        )


def _attn_mask(ws):
    """Return single-window attention mask for shifted windows: (ws², ws²)."""
    # 3x3 window grid, center window at (ws,ws)-(2*ws,2*ws)
    g = torch.zeros(1, ws * 3, ws * 3, 1)
    cnt = 0
    for h in (slice(0, ws), slice(ws, ws * 2), slice(ws * 2, None)):
        for w in (slice(0, ws), slice(ws, ws * 2), slice(ws * 2, None)):
            g[:, h, w, :] = cnt
            cnt += 1
    c = g[:, ws : 2 * ws, ws : 2 * ws, :].reshape(ws * ws)
    d = c.unsqueeze(0) - c.unsqueeze(1)
    return d.masked_fill(d != 0, -100.0).masked_fill(d == 0, 0.0)  # (ws², ws²)


class SwinEncoder(nn.Module):
    """Swin encoder; ``stages`` controls how much spatial detail reaches the decoder.

    With ``img_size=64``, ``patch_size=4`` and four stages the output grid collapses
    to 2x2 = 4 tokens, which is very coarse for a glyph built from seven parts: the
    decoder cross-attends to four vectors when it has to name a component that
    occupies a small region.  In-domain accuracy is unaffected (it saturates), but
    unseen characters depend on exactly that spatial detail, so the number of
    stages is exposed: three stages give 4x4 = 16 tokens, two give 8x8 = 64.  Fewer
    stages is also *cheaper*, since a whole stage and its patch merge disappear.

    ``depths`` holds the block count per stage and ``nhead`` the head count; both
    are sliced to ``stages``.  Note the two are index-aligned, so shortening one
    without the other silently pairs blocks with the wrong head count.

    ``pos_embed`` adds an absolute 2-D positional vector to every output token.
    Without it the encoder is *position-invariant as a multiset*: the patch
    projection is a non-overlapping convolution, the only other positional signal
    is a within-window relative bias, and the decoder's cross-attention has no
    positional term.  Measured on the 1024-token model, ink placed at patch (2,2)
    and at patch (24,24) produced bit-identical memory multisets (max gap 0.0) and
    therefore the same IDS -- the model could not see where a stroke was, only
    which local textures existed.  The flag is opt-in so checkpoints written
    before it still rebuild.
    """

    DEFAULT_DEPTHS: tuple[int, ...] = (2, 2, 6, 2)

    def __init__(
        self,
        img_size=128,
        patch_size=4,
        in_chans=1,
        embed_dim=128,
        depths=(2, 2, 6, 2),
        nhead=(4, 8, 16, 32),
        ws=8,
        drop=0.0,
        out_dim=256,
        stages: int | None = None,
        pos_embed: bool = False,
    ):
        super().__init__()
        if stages is not None:
            stages = max(1, min(stages, len(depths)))
            depths = tuple(depths[:stages])
            nhead = tuple(nhead[:stages])
        self.depths = tuple(depths)
        self.pe = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.nb = nn.LayerNorm(embed_dim)
        dim = embed_dim
        self.stages, self.merges = nn.ModuleList(), nn.ModuleList()
        H = img_size // patch_size
        self.masks = nn.ParameterList()
        for i in range(len(depths)):
            s = nn.ModuleList()
            for j in range(depths[i]):
                s.append(SwinBlock(dim, ws, nhead[i], shift=(j % 2 == 1), drop=drop))
            self.stages.append(s)
            if i < len(depths) - 1:
                self.merges.append(PatchMerge(dim))
                dim *= 2
            self.masks.append(nn.Parameter(_attn_mask(ws), requires_grad=False))
            H //= 2
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_dim)
        # Output grid side: halved once per patch merge, i.e. once per stage
        # except the last.  Computed separately because the loop's ``H //= 2``
        # above also runs after the final stage (harmless there, wrong here).
        grid = img_size // patch_size // (2 ** (len(self.depths) - 1))
        self.out_grid: tuple[int, int] = (grid, grid)
        self.pos = (
            nn.Parameter(torch.zeros(1, grid * grid, out_dim)) if pos_embed else None
        )
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.ndim >= 2:
                nn.init.trunc_normal_(p, std=0.02)

    def forward(self, x):
        x = self.pe(x).permute(0, 2, 3, 1)
        x = self.nb(x)
        for i, (stage, mask) in enumerate(zip(self.stages, self.masks)):
            for block in stage:
                x = block(x, mask)
            if i < len(self.stages) - 1:
                x = self.merges[i](x)
        x = self.norm(x)
        B, H, W, D = x.shape
        out = self.proj(x.view(B, H * W, D))
        if self.pos is not None:
            out = out + self.pos[:, : out.shape[1]]
        return out
