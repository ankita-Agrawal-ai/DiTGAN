"""
Multi-Noise Diffusion Model
============================
Implements the generalized forward/reverse diffusion process described in
Section II-A of the paper:

    H(t) = (1 - S_{1:t}) ⊙ ( M_{1:t} ⊙ sqrt(alpha_bar_t) H(0)
                             + sqrt(1 - alpha_bar_t) eps )
           + sum_{k=1}^{t} S_{k,t} ⊙ r_k                                  (Eq. 5)

which unifies:
    - Additive Gaussian diffusion      (M_{1:t}=1, S_{1:t}=0)             (Eq. 1)
    - Multiplicative speckle diffusion (eps=0,     S_{1:t}=0)             (Eq. 2)
    - Impulsive replacement diffusion  (eps=0,     M_{1:t}=1)             (Eq. 3-4)

Theorem 1 (reduction to individual noise models), Theorem 2 (closed-form
marginal conditional H(t)|H(0)) and Theorem 3 (closed-form marginal
posterior of the clean estimate) are all realized numerically here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def make_beta_schedule(timesteps: int, beta_start: float, beta_end: float,
                        schedule: str = "linear") -> torch.Tensor:
    """Variance schedule {1 - alpha_t}_{t=1}^T."""
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps)
    if schedule == "cosine":
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.999)
    raise ValueError(f"Unknown schedule: {schedule}")


@dataclass
class NoiseFieldConfig:
    speckle_sigma: float = 0.15   # log-normal sigma_m,t for multiplicative speckle
    impulse_prob: float = 0.05    # Bernoulli p_t for impulsive replacement


class MultiNoiseDiffusion:
    """
    Generalized multi-noise forward/reverse diffusion process operating on a
    multi-modal input tensor H of shape (B, C, H, W) with C=2 (SAR VH + NDWI).
    """

    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02, schedule: str = "linear",
                 noise_cfg: NoiseFieldConfig | None = None,
                 device: str | torch.device = "cpu"):
        self.T = timesteps
        self.device = torch.device(device)
        self.noise_cfg = noise_cfg or NoiseFieldConfig()

        betas = make_beta_schedule(timesteps, beta_start, beta_end, schedule).to(self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod                      # alpha_bar_t
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    # ------------------------------------------------------------------ #
    # Noise field samplers
    # ------------------------------------------------------------------ #
    def sample_gaussian_noise(self, shape) -> torch.Tensor:
        return torch.randn(shape, device=self.device)

    def sample_speckle_field(self, shape) -> torch.Tensor:
        """Log-normal multiplicative field m_t with E[m_t]=1 (Sec II-A-b)."""
        sigma = self.noise_cfg.speckle_sigma
        log_m = torch.randn(shape, device=self.device) * sigma - 0.5 * sigma ** 2
        return torch.exp(log_m)

    def sample_impulse_mask(self, shape) -> torch.Tensor:
        """Bernoulli mask s_t (Sec II-A-c)."""
        p = self.noise_cfg.impulse_prob
        return torch.bernoulli(torch.full(shape, p, device=self.device))

    def sample_impulse_values(self, shape) -> torch.Tensor:
        """Replacement intensities r_t ~ U(0, 1)."""
        return torch.rand(shape, device=self.device)

    # ------------------------------------------------------------------ #
    # Forward process: generalized multi-noise corruption (Eq. 5)
    # ------------------------------------------------------------------ #
    def q_sample(self, H0: torch.Tensor, t: torch.Tensor,
                  noise_types=("gaussian", "speckle", "impulse")):
        """
        Corrupt a clean batch H0 (B, C, H, W) up to diffusion step t (B,)
        using the requested combination of noise types. Returns:
            Ht, aux  where aux contains the composite noise variables
            C_{1:t} = {M_{1:t}, S_{1:t}, sum_k S_{k,t} r_k, eps}
            needed for the closed-form posterior (Theorem 2/3).
        """
        B, C, Hh, Ww = H0.shape
        shape = H0.shape

        sqrt_abar = self.sqrt_alphas_cumprod[t].view(B, 1, 1, 1)
        sqrt_one_minus_abar = self.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1, 1)

        # --- Gaussian component ---
        if "gaussian" in noise_types:
            eps = self.sample_gaussian_noise(shape)
        else:
            eps = torch.zeros(shape, device=self.device)

        # --- Multiplicative speckle component M_{1:t} ---
        if "speckle" in noise_types:
            t_max = int(t.max().item()) + 1
            M = torch.ones(shape, device=self.device)
            for k in range(t_max):
                active = (t >= k).view(B, 1, 1, 1).float()
                m_k = self.sample_speckle_field(shape)
                M = M * (active * m_k + (1 - active))
        else:
            M = torch.ones(shape, device=self.device)

        # --- Impulsive component: accumulated mask S_{1:t} and replacements ---
        if "impulse" in noise_types:
            t_max = int(t.max().item()) + 1
            S_1t = torch.ones(shape, device=self.device)   # product (1 - s_i)
            impulse_accum = torch.zeros(shape, device=self.device)
            for k in range(t_max):
                active = (t >= k).view(B, 1, 1, 1).float()
                s_k = self.sample_impulse_mask(shape) * active
                r_k = self.sample_impulse_values(shape)
                # pixels newly replaced at step k, only if still "unreplaced"
                newly = s_k * S_1t
                impulse_accum = impulse_accum + newly * r_k
                S_1t = S_1t * (1 - s_k)
        else:
            S_1t = torch.ones(shape, device=self.device)
            impulse_accum = torch.zeros(shape, device=self.device)

        # Eq. (5): non-impulsive pixels follow Gaussian/speckle corruption,
        # impulsive pixels are overwritten by accumulated replacement values.
        Ht = S_1t * (M * sqrt_abar * H0 + sqrt_one_minus_abar * eps) + impulse_accum

        aux = {
            "eps": eps,
            "M_1t": M,
            "S_1t": S_1t,
            "impulse_accum": impulse_accum,
            "sqrt_abar": sqrt_abar,
            "sqrt_one_minus_abar": sqrt_one_minus_abar,
        }
        return Ht, aux

    # ------------------------------------------------------------------ #
    # Reverse process: closed-form clean estimate given network predictions
    # ------------------------------------------------------------------ #
    def predict_H0(self, Ht: torch.Tensor, t: torch.Tensor,
                    eps_hat: torch.Tensor, inv_speckle_hat: torch.Tensor,
                    impulse_conf_hat: torch.Tensor, impulse_val_hat: torch.Tensor):
        """
        Reconstruct the clean estimate Hb(0) from network predictions,
        combining Eq. (7)-(9) / Eq. (11):

            Hb0 = (1 - s_hat) ⊙ [ M_hat^{-1} ⊙ (1/sqrt(abar_t)) ⊙
                                   (Ht - sqrt(1-abar_t) * eps_hat) ]
                  + s_hat ⊙ r_hat
        """
        B = Ht.shape[0]
        sqrt_abar = self.sqrt_alphas_cumprod[t].view(B, 1, 1, 1)
        sqrt_one_minus_abar = self.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1, 1)

        gaussian_removed = (Ht - sqrt_one_minus_abar * eps_hat) / sqrt_abar.clamp_min(1e-8)
        speckle_corrected = inv_speckle_hat * gaussian_removed

        H0_hat = (1 - impulse_conf_hat) * speckle_corrected + impulse_conf_hat * impulse_val_hat
        return H0_hat

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(0, self.T, (batch_size,), device=self.device)
