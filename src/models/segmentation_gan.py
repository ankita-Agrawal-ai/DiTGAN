"""
GAN-Based Segmentation with Graph Regularization
==================================================
Implements Section II-B: a conditional adversarial segmentation network that
maps the denoised multi-modal representation Hb(0) to a probabilistic flood
mask Yb = G_seg(Hb(0)) (Eq. 14-15), with a discriminator D(.) trained to
distinguish real ground-truth masks from generated ones (Eq. 17-19).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def conv_block(in_ch, out_ch, use_sn=False, norm=True, act=True, stride=1, kernel=3):
    pad = kernel // 2
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad)
    if use_sn:
        conv = spectral_norm(conv)
    layers = [conv]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch, affine=True))
    if act:
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class SegmentationGenerator(nn.Module):
    """
    U-Net style generator G_seg: Hb(0) in R^{k x k x 2} -> Yb in [0,1]^{k x k}
    (Eq. 14-15).
    """

    def __init__(self, in_channels: int = 2, base_channels: int = 64):
        super().__init__()
        c = base_channels
        # Encoder
        self.enc1 = conv_block(in_channels, c)
        self.enc2 = conv_block(c, c * 2, stride=2)
        self.enc3 = conv_block(c * 2, c * 4, stride=2)
        self.bottleneck = conv_block(c * 4, c * 4)

        # Decoder with skip connections
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = conv_block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = conv_block(c * 2, c)

        self.out_conv = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, H0_hat: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(H0_hat)          # (B, c, H, W)
        e2 = self.enc2(e1)              # (B, 2c, H/2, W/2)
        e3 = self.enc3(e2)              # (B, 4c, H/4, W/4)
        b = self.bottleneck(e3)

        d2 = self.up2(b)
        d2 = torch.nn.functional.interpolate(d2, size=e2.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = torch.nn.functional.interpolate(d1, size=e1.shape[-2:], mode="nearest")
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        logits = self.out_conv(d1)
        logits = torch.nn.functional.interpolate(logits, size=H0_hat.shape[-2:], mode="bilinear",
                                                   align_corners=False)
        return torch.sigmoid(logits)    # Y_hat in [0, 1]^{k x k}


class SegmentationDiscriminator(nn.Module):
    """
    PatchGAN-style discriminator D(.) operating solely on segmentation masks
    (Eq. 17-18). Accepts (B, 1, H, W) masks (real or generated).
    """

    def __init__(self, base_channels: int = 64, use_spectral_norm: bool = True):
        super().__init__()
        c = base_channels
        sn = use_spectral_norm
        self.net = nn.Sequential(
            conv_block(1, c, use_sn=sn, norm=False, stride=2),
            conv_block(c, c * 2, use_sn=sn, stride=2),
            conv_block(c * 2, c * 4, use_sn=sn, stride=2),
            conv_block(c * 4, c * 4, use_sn=sn, stride=1),
        )
        conv = nn.Conv2d(c * 4, 1, kernel_size=3, padding=1)
        self.out_conv = spectral_norm(conv) if sn else conv

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        x = self.net(mask)
        x = self.out_conv(x)
        return torch.sigmoid(x.mean(dim=[1, 2, 3]))  # scalar real/fake score per sample
