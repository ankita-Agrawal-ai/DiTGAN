"""
Jensen-Shannon Divergence Diffusion Loss
==========================================
Implements Eq. (12)-(13): for each noise type n in {Gaussian, Speckle,
Impulse}, a symmetric JS-divergence between the predicted denoised
distribution and the ground-truth data distribution is computed and
aggregated with per-type weights lambda_n.

Since exact densities p_data and p_theta are unavailable in closed form for
image batches, we adopt the standard practical estimator: Gaussian kernel
density matching between the empirical residual distributions, which reduces
exactly to the closed-form JSD between two Gaussians when both distributions
are modeled as N(mu, sigma^2) (consistent with Theorem 2/3's Gaussian
marginal/posterior forms).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_kl(mu_p, sigma_p, mu_q, sigma_q, eps: float = 1e-8):
    """KL( N(mu_p, sigma_p^2) || N(mu_q, sigma_q^2) ), elementwise, then mean."""
    sigma_p = sigma_p.clamp_min(eps)
    sigma_q = sigma_q.clamp_min(eps)
    kl = torch.log(sigma_q / sigma_p) + (sigma_p ** 2 + (mu_p - mu_q) ** 2) / (2 * sigma_q ** 2) - 0.5
    return kl.mean()


def _batch_gaussian_stats(x: torch.Tensor):
    """Per-channel mean/std across the batch and spatial dims."""
    mu = x.mean(dim=[0, 2, 3], keepdim=True)
    sigma = x.std(dim=[0, 2, 3], keepdim=True) + 1e-6
    return mu, sigma


def jsd_loss_single(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Symmetric JSD between the predicted and target tensors, approximated via
    their fitted per-channel Gaussians m = 0.5*(p_data + p_theta) (Eq. 12).
    """
    mu_p, sigma_p = _batch_gaussian_stats(target)     # p_data
    mu_q, sigma_q = _batch_gaussian_stats(pred)        # p_theta

    mu_m = 0.5 * (mu_p + mu_q)
    sigma_m = torch.sqrt(0.5 * (sigma_p ** 2 + sigma_q ** 2) + 0.25 * (mu_p - mu_q) ** 2)

    kl_p_m = _gaussian_kl(mu_p, sigma_p, mu_m, sigma_m)
    kl_q_m = _gaussian_kl(mu_q, sigma_q, mu_m, sigma_m)
    jsd = 0.5 * kl_p_m + 0.5 * kl_q_m

    # Complement with a direct sample-level term so the loss is also
    # sensitive to per-pixel discrepancies, not just first/second moments.
    l2_term = F.mse_loss(pred, target)
    return jsd + l2_term


def multi_noise_jsd_loss(pred_dict: dict, target_dict: dict, weights: dict) -> torch.Tensor:
    """
    Aggregated multi-noise JSD loss (Eq. 13):
        L_JSD^total = sum_n lambda_n * L_JSD^(n)

    pred_dict / target_dict keys expected: "gaussian", "speckle", "impulse".
    """
    total = 0.0
    for key in ("gaussian", "speckle", "impulse"):
        if key in pred_dict and key in target_dict:
            total = total + weights.get(key, 1.0) * jsd_loss_single(pred_dict[key], target_dict[key])
    return total
