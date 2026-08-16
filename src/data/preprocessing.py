"""
Dataset Curation and Preprocessing
=====================================
Implements the data preparation pipeline described in Section II and
Supplementary Section S3:

  1. Compute NDWI from Sentinel-2 green/NIR bands:
        NDWI = (Green - NIR) / (Green + NIR)
  2. Co-register Sentinel-1 VH and Sentinel-2 NDWI rasters.
  3. Stack into a two-channel multi-modal representation H in R^{h x w x 2}.
  4. Extract fixed-size (default 50x50 @ 10m) patches, with train/val/test
     partitioning and optional augmentation (flips / rotations), matching
     the patch distribution reported in Supplementary Table S1.

Usage:
    python -m src.data.preprocessing --input_dir <raw_scene_dir> \
        --output_dir <patches_dir> --patch_size 50 --augment
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover
    rasterio = None


def compute_ndwi(green: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """NDWI = (Green - NIR) / (Green + NIR)."""
    return (green.astype(np.float32) - nir.astype(np.float32)) / (
        green.astype(np.float32) + nir.astype(np.float32) + eps
    )


def read_raster(path: str) -> np.ndarray:
    if rasterio is None:
        raise ImportError("rasterio is required for reading GeoTIFF rasters. "
                           "Install with `pip install rasterio`.")
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def normalize(x: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    lo = np.nanpercentile(x, 1) if lo is None else lo
    hi = np.nanpercentile(x, 99) if hi is None else hi
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo + 1e-8)


def build_multimodal_stack(vh_path: str, green_path: str, nir_path: str) -> np.ndarray:
    """
    Returns H0 in R^{h x w x 2}: channel 0 = normalized SAR VH, channel 1 = NDWI.
    """
    vh = read_raster(vh_path)
    green = read_raster(green_path)
    nir = read_raster(nir_path)

    vh_norm = normalize(vh)
    ndwi = compute_ndwi(green, nir)
    ndwi_norm = normalize(ndwi, lo=-1.0, hi=1.0)

    h = min(vh_norm.shape[0], ndwi_norm.shape[0])
    w = min(vh_norm.shape[1], ndwi_norm.shape[1])
    stack = np.stack([vh_norm[:h, :w], ndwi_norm[:h, :w]], axis=-1)
    return stack.astype(np.float32)


def extract_patches(stack: np.ndarray, mask: np.ndarray, patch_size: int = 50,
                     stride: int | None = None):
    """Yield (H_patch, Y_patch) pairs of shape (p, p, 2) and (p, p)."""
    stride = stride or patch_size
    h, w, _ = stack.shape
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            h_patch = stack[y:y + patch_size, x:x + patch_size, :]
            y_patch = mask[y:y + patch_size, x:x + patch_size]
            yield h_patch, y_patch


def augment_patch(h_patch: np.ndarray, y_patch: np.ndarray):
    """Random flip / 90-degree rotation augmentation."""
    if random.random() < 0.5:
        h_patch = np.flip(h_patch, axis=1).copy()
        y_patch = np.flip(y_patch, axis=1).copy()
    if random.random() < 0.5:
        h_patch = np.flip(h_patch, axis=0).copy()
        y_patch = np.flip(y_patch, axis=0).copy()
    k = random.choice([0, 1, 2, 3])
    h_patch = np.rot90(h_patch, k, axes=(0, 1)).copy()
    y_patch = np.rot90(y_patch, k, axes=(0, 1)).copy()
    return h_patch, y_patch


def process_region(input_dir: str, output_dir: str, patch_size: int = 50,
                    augment: bool = True, val_frac: float = 0.1, test_frac: float = 0.1,
                    aug_factor: int = 4, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    stack = build_multimodal_stack(
        os.path.join(input_dir, "sentinel1_vh.tif"),
        os.path.join(input_dir, "sentinel2_green.tif"),
        os.path.join(input_dir, "sentinel2_nir.tif"),
    )
    mask = read_raster(os.path.join(input_dir, "flood_mask.tif"))
    mask = (mask > 0.5).astype(np.float32)

    patches = list(extract_patches(stack, mask, patch_size))
    random.shuffle(patches)

    n = len(patches)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test

    splits = {
        "train": patches[:n_train],
        "val": patches[n_train:n_train + n_val],
        "test": patches[n_train + n_val:],
    }

    for split, items in splits.items():
        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        idx = 0
        for h_patch, y_patch in items:
            np.savez_compressed(os.path.join(split_dir, f"patch_{idx:06d}.npz"),
                                 H=h_patch, Y=y_patch)
            idx += 1
            if augment and split == "train":
                for _ in range(aug_factor):
                    h_aug, y_aug = augment_patch(h_patch, y_patch)
                    np.savez_compressed(os.path.join(split_dir, f"patch_{idx:06d}.npz"),
                                         H=h_aug, Y=y_aug)
                    idx += 1
        print(f"[{split}] wrote {idx} patches to {split_dir}")


def main():
    parser = argparse.ArgumentParser(description="DiTGAN dataset preprocessing")
    parser.add_argument("--input_dir", required=True,
                         help="Directory with sentinel1_vh.tif, sentinel2_green.tif, "
                              "sentinel2_nir.tif, flood_mask.tif")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--patch_size", type=int, default=50)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--aug_factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    process_region(args.input_dir, args.output_dir, args.patch_size, args.augment,
                    args.val_frac, args.test_frac, args.aug_factor, args.seed)


if __name__ == "__main__":
    main()
