"""
Graph Laplacian Boundary Regularization
=========================================
Implements Section II-C / Eq. (20)-(23): the image grid is modeled as an
implicit 8-connected graph G = (V, E) over the denoised multi-modal
representation Hb(0). A weighted adjacency matrix W is built from feature
similarity (Eq. 20), and the boundary-aware regularizer

    L_GL = sum_i sum_{j in N(i)} w_ij * (Yb_i - Yb_j) * (Y_i - Y_j)        (Eq. 23)

is computed, restricted to the boundary pixel set extracted from the
ground-truth mask via morphological edge detection.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# The 8 neighbor offsets (dy, dx) for a pixel's local neighborhood N(i).
_NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                     (0, -1),           (0, 1),
                     (1, -1),  (1, 0),  (1, 1)]


def boundary_mask_from_gt(y_gt: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """
    Extracts the boundary pixel set from the ground-truth mask using
    morphological edge detection (dilation - erosion), implemented with
    max/min pooling on binary masks. y_gt: (B, 1, H, W) in {0, 1}.
    """
    k = 2 * dilation + 1
    dilated = F.max_pool2d(y_gt, kernel_size=k, stride=1, padding=dilation)
    eroded = -F.max_pool2d(-y_gt, kernel_size=k, stride=1, padding=dilation)
    boundary = (dilated - eroded).clamp(0, 1)
    return boundary


def _shifted(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift a (B, C, H, W) tensor by (dy, dx) with edge replication padding."""
    x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    H, W = x.shape[-2:]
    return x_pad[..., 1 + dy: 1 + dy + H, 1 + dx: 1 + dx + W]


def graph_laplacian_loss(H0_hat: torch.Tensor, Y_hat: torch.Tensor, Y_gt: torch.Tensor,
                          sigma: float = 0.5, boundary_only: bool = True) -> torch.Tensor:
    """
    Boundary-aware cross-Laplacian regularization term (Eq. 20-23).

    Args:
        H0_hat: denoised multi-modal representation, (B, C, H, W)
        Y_hat:  predicted probabilistic flood mask, (B, 1, H, W) in [0, 1]
        Y_gt:   ground-truth binary flood mask, (B, 1, H, W) in {0, 1}
        sigma:  bandwidth for the adjacency similarity kernel
        boundary_only: restrict the summation to boundary pixels (as in the paper)

    Returns:
        scalar tensor L_GL
    """
    if boundary_only:
        b_mask = boundary_mask_from_gt(Y_gt)
    else:
        b_mask = torch.ones_like(Y_gt)

    loss = 0.0
    for dy, dx in _NEIGHBOR_OFFSETS:
        H_shift = _shifted(H0_hat, dy, dx)
        Y_hat_shift = _shifted(Y_hat, dy, dx)
        Y_gt_shift = _shifted(Y_gt, dy, dx)

        # Eq. (20): w_ij = exp(-||Hb_i - Hb_j||_2^2 / sigma^2)
        diff_sq = ((H0_hat - H_shift) ** 2).sum(dim=1, keepdim=True)
        w_ij = torch.exp(-diff_sq / (sigma ** 2 + 1e-8))

        term = w_ij * (Y_hat - Y_hat_shift) * (Y_gt - Y_gt_shift)
        term = term * b_mask
        loss = loss + term.sum()

    # normalize by number of boundary pixels (avoid degenerate scaling)
    n_boundary = b_mask.sum().clamp_min(1.0)
    return loss / n_boundary
