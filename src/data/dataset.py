"""
PyTorch Dataset for multi-modal SAR/optical flood patches.

Expects patches stored as .npz files (produced by src/data/preprocessing.py)
each containing:
    H : (patch_size, patch_size, 2) float32   - [SAR VH, NDWI]
    Y : (patch_size, patch_size)    float32   - binary flood mask
"""

from __future__ import annotations

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class FloodPatchDataset(Dataset):
    def __init__(self, patch_dir: str, transform=None):
        self.paths = sorted(glob.glob(os.path.join(patch_dir, "*.npz")))
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No .npz patches found in {patch_dir}")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = np.load(self.paths[idx])
        H = data["H"].astype(np.float32)   # (p, p, 2)
        Y = data["Y"].astype(np.float32)   # (p, p)

        H = torch.from_numpy(H).permute(2, 0, 1).contiguous()   # (2, p, p)
        Y = torch.from_numpy(Y).unsqueeze(0).contiguous()       # (1, p, p)

        if self.transform is not None:
            H, Y = self.transform(H, Y)

        return {"H0": H, "Y": Y}


def build_dataloader(patch_dir: str, batch_size: int = 16, shuffle: bool = True,
                      num_workers: int = 4):
    dataset = FloodPatchDataset(patch_dir)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=shuffle,
    )
