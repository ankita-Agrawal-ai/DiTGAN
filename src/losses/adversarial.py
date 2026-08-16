"""
Adversarial BCE-based losses
==============================
Implements Eq. (17)-(19): the discriminator is optimized to maximize
    L_D = E[log D(Y)] + E[log(1 - D(Yb))]
while the generator minimizes
    L_adv = E[-log D(Yb)]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def discriminator_loss(d_real: torch.Tensor, d_fake: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L_D (Eq. 18); d_real/d_fake are discriminator scores in [0,1]."""
    real_loss = -torch.log(d_real.clamp_min(eps)).mean()
    fake_loss = -torch.log((1 - d_fake).clamp_min(eps)).mean()
    return real_loss + fake_loss


def generator_adversarial_loss(d_fake: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L_adv (Eq. 19)."""
    return -torch.log(d_fake.clamp_min(eps)).mean()


def segmentation_pixel_loss(y_hat: torch.Tensor, y_gt: torch.Tensor) -> torch.Tensor:
    """Auxiliary pixel-wise BCE + Dice loss to stabilize early GAN training."""
    bce = F.binary_cross_entropy(y_hat.clamp(1e-6, 1 - 1e-6), y_gt)
    intersection = (y_hat * y_gt).sum(dim=[1, 2, 3])
    union = y_hat.sum(dim=[1, 2, 3]) + y_gt.sum(dim=[1, 2, 3])
    dice = 1 - (2 * intersection + 1e-6) / (union + 1e-6)
    return bce + dice.mean()
