"""
Diffusion Transformer (DiT) backbone
=====================================
Implements the reverse-diffusion noise-prediction network described in
Section II-A-i of the paper. Given a noisy multi-modal input H(t) of shape
(B, C, H, W) with C=2 (Sentinel-1 VH + Sentinel-2 NDWI) and diffusion
timestep t, the network predicts, per modality m:

    eps_hat^(m)            - additive Gaussian noise estimate
    inv_speckle_hat^(m)    - estimated inverse accumulated speckle field
    impulse_conf_hat^(m)   - impulsive-corruption confidence map (in [0,1])
    impulse_val_hat^(m)    - estimated clean replacement values

corresponding to Eq. (10)-(11) and used inside MultiNoiseDiffusion.predict_H0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb


class TimeMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.embed = SinusoidalTimeEmbedding(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t):
        return self.net(self.embed(t))


class PatchEmbed(nn.Module):
    """Convolutional patch embedding: (B, C, H, W) -> (B, N, D)."""

    def __init__(self, in_channels: int, patch_size: int, embed_dim: int, img_size: int):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.n_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size

    def forward(self, x):
        x = self.proj(x)                       # (B, D, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)        # (B, N, D)
        return x


class PatchUnembed(nn.Module):
    """(B, N, D) -> (B, C_out, H, W) via linear projection + pixel shuffle."""

    def __init__(self, embed_dim: int, patch_size: int, out_channels: int, grid_size: int):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = grid_size
        self.out_channels = out_channels
        self.proj = nn.Linear(embed_dim, patch_size * patch_size * out_channels)

    def forward(self, x):
        B, N, D = x.shape
        x = self.proj(x)  # (B, N, p*p*C)
        x = x.transpose(1, 2).reshape(
            B, self.out_channels * self.patch_size * self.patch_size,
            self.grid_size, self.grid_size,
        )
        x = nn.functional.pixel_shuffle(x, self.patch_size)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )
        self.time_proj = nn.Linear(dim, dim)

    def forward(self, x, t_emb):
        # FiLM-style additive time conditioning
        x = x + self.time_proj(t_emb).unsqueeze(1)
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class DiffusionTransformer(nn.Module):
    """
    Encoder-decoder Diffusion Transformer with skip connections
    (matches Fig. 1, block 3: "DIFFUSION TRANSFORMER NOISE PREDICTION NETWORK").

    Produces, for a stack of modalities (default 2: SAR VH, optical NDWI):
      - eps_hat            : (B, C, H, W)  Gaussian noise estimate
      - inv_speckle_hat    : (B, C, H, W)  positive multiplicative correction field
      - impulse_conf_hat   : (B, C, H, W)  in [0, 1], impulsive corruption confidence
      - impulse_val_hat    : (B, C, H, W)  in [0, 1], estimated clean replacement value
    """

    def __init__(self, img_size: int = 50, in_channels: int = 2, patch_size: int = 5,
                 hidden_dim: int = 256, depth: int = 6, num_heads: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.img_size = img_size
        self.in_channels = in_channels

        self.patch_embed = PatchEmbed(in_channels, patch_size, hidden_dim, img_size)
        n_patches = self.patch_embed.n_patches
        grid_size = self.patch_embed.grid_size

        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.time_mlp = TimeMLP(hidden_dim, hidden_dim)

        half_depth = depth // 2
        self.encoder_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads, mlp_ratio, dropout) for _ in range(half_depth)]
        )
        self.decoder_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads, mlp_ratio, dropout) for _ in range(depth - half_depth)]
        )
        self.skip_fuse = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(min(len(self.encoder_blocks), len(self.decoder_blocks)))]
        )

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Four separate output heads, each unembedded back to pixel space.
        self.head_eps = PatchUnembed(hidden_dim, patch_size, in_channels, grid_size)
        self.head_inv_speckle = PatchUnembed(hidden_dim, patch_size, in_channels, grid_size)
        self.head_impulse_conf = PatchUnembed(hidden_dim, patch_size, in_channels, grid_size)
        self.head_impulse_val = PatchUnembed(hidden_dim, patch_size, in_channels, grid_size)

    def forward(self, Ht: torch.Tensor, t: torch.Tensor):
        B = Ht.shape[0]
        x = self.patch_embed(Ht) + self.pos_embed
        t_emb = self.time_mlp(t)

        skips = []
        for blk in self.encoder_blocks:
            x = blk(x, t_emb)
            skips.append(x)

        for i, blk in enumerate(self.decoder_blocks):
            if i < len(skips):
                skip = skips[-(i + 1)]
                x = torch.cat([x, skip], dim=-1)
                x = self.skip_fuse[i](x)
            x = blk(x, t_emb)

        x = self.final_norm(x)

        eps_hat = self.head_eps(x)
        inv_speckle_hat = torch.nn.functional.softplus(self.head_inv_speckle(x)) + 1e-3
        impulse_conf_hat = torch.sigmoid(self.head_impulse_conf(x))
        impulse_val_hat = torch.sigmoid(self.head_impulse_val(x))

        return {
            "eps_hat": eps_hat,
            "inv_speckle_hat": inv_speckle_hat,
            "impulse_conf_hat": impulse_conf_hat,
            "impulse_val_hat": impulse_val_hat,
        }
