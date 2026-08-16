"""
Inference script: run DiTGAN on a full scene (tiled) or a single patch.

Usage:
    python -m src.inference \
        --checkpoint checkpoints/ditgan_best.pt \
        --sentinel1 path/to/vh.tif \
        --sentinel2_green path/to/green.tif \
        --sentinel2_nir path/to/nir.tif \
        --output flood_mask_pred.tif
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import yaml

from src.data.preprocessing import build_multimodal_stack
from src.models.diffusion import MultiNoiseDiffusion, NoiseFieldConfig
from src.models.dit import DiffusionTransformer
from src.models.segmentation_gan import SegmentationGenerator

try:
    import rasterio
    from rasterio.transform import Affine
except ImportError:
    rasterio = None


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def tile_scene(stack: np.ndarray, patch_size: int):
    h, w, _ = stack.shape
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    padded = np.pad(stack, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    tiles, coords = [], []
    for y in range(0, padded.shape[0], patch_size):
        for x in range(0, padded.shape[1], patch_size):
            tiles.append(padded[y:y + patch_size, x:x + patch_size, :])
            coords.append((y, x))
    return tiles, coords, padded.shape[:2], (h, w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sentinel1", type=str, required=True)
    parser.add_argument("--sentinel2_green", type=str, required=True)
    parser.add_argument("--sentinel2_nir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    patch_size = cfg["data"]["patch_size"]

    dit = DiffusionTransformer(
        img_size=patch_size, in_channels=cfg["data"]["in_channels"],
        patch_size=cfg["dit"]["patch_embed_size"], hidden_dim=cfg["dit"]["hidden_dim"],
        depth=cfg["dit"]["depth"], num_heads=cfg["dit"]["num_heads"],
        mlp_ratio=cfg["dit"]["mlp_ratio"], dropout=cfg["dit"]["dropout"],
    ).to(device)
    generator = SegmentationGenerator(
        in_channels=cfg["data"]["in_channels"],
        base_channels=cfg["segmentation_gan"]["generator_base_channels"],
    ).to(device)
    diffusion = MultiNoiseDiffusion(
        timesteps=cfg["diffusion"]["timesteps"], beta_start=cfg["diffusion"]["beta_start"],
        beta_end=cfg["diffusion"]["beta_end"], schedule=cfg["diffusion"]["schedule"],
        noise_cfg=NoiseFieldConfig(speckle_sigma=cfg["diffusion"]["speckle_sigma"],
                                    impulse_prob=cfg["diffusion"]["impulse_prob"]),
        device=device,
    )

    ckpt = torch.load(args.checkpoint, map_location=device)
    dit.load_state_dict(ckpt["dit"])
    generator.load_state_dict(ckpt["generator"])
    dit.eval()
    generator.eval()

    stack = build_multimodal_stack(args.sentinel1, args.sentinel2_green, args.sentinel2_nir)
    tiles, coords, padded_shape, orig_shape = tile_scene(stack, patch_size)

    full_pred = np.zeros(padded_shape, dtype=np.float32)

    with torch.no_grad():
        for tile, (y, x) in zip(tiles, coords):
            H0 = torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t = torch.zeros(1, dtype=torch.long, device=device)  # near-clean regime
            Ht, _ = diffusion.q_sample(H0, t)
            dit_out = dit(Ht, t)
            H0_hat = diffusion.predict_H0(
                Ht, t, dit_out["eps_hat"], dit_out["inv_speckle_hat"],
                dit_out["impulse_conf_hat"], dit_out["impulse_val_hat"],
            )
            Y_hat = generator(H0_hat).squeeze().cpu().numpy()
            full_pred[y:y + patch_size, x:x + patch_size] = Y_hat

    full_pred = full_pred[:orig_shape[0], :orig_shape[1]]
    binary_mask = (full_pred >= args.threshold).astype(np.uint8)

    if rasterio is not None:
        with rasterio.open(args.sentinel1) as src:
            profile = src.profile
        profile.update(dtype=rasterio.uint8, count=1)
        with rasterio.open(args.output, "w", **profile) as dst:
            dst.write(binary_mask, 1)
        print(f"Wrote predicted flood mask to {args.output}")
    else:
        np.save(args.output.replace(".tif", ".npy"), binary_mask)
        print("rasterio not installed; wrote mask as .npy instead.")


if __name__ == "__main__":
    main()
