"""
Evaluation script.

Usage:
    python -m src.evaluate --config configs/default.yaml \
        --checkpoint checkpoints/ditgan_best.pt \
        --dataset_dir data/patches/Odisha/test
"""

from __future__ import annotations

import argparse

import torch
import yaml
from tqdm import tqdm

from src.data.dataset import build_dataloader
from src.models.diffusion import MultiNoiseDiffusion, NoiseFieldConfig
from src.models.dit import DiffusionTransformer
from src.models.segmentation_gan import SegmentationGenerator
from src.utils.metrics import RunningMetrics


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_timestep_frac", type=float, default=0.25,
                         help="Fraction of T used to draw evaluation timesteps "
                              "(lower = less corruption at test time).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")

    dit = DiffusionTransformer(
        img_size=cfg["data"]["patch_size"], in_channels=cfg["data"]["in_channels"],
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

    loader = build_dataloader(args.dataset_dir, args.batch_size, shuffle=False, num_workers=4)
    running = RunningMetrics()

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            H0 = batch["H0"].to(device)
            Y_gt = batch["Y"].to(device)
            B = H0.shape[0]

            t_max = max(1, int(diffusion.T * args.eval_timestep_frac))
            t = torch.randint(0, t_max, (B,), device=device)
            Ht, _ = diffusion.q_sample(H0, t)

            dit_out = dit(Ht, t)
            H0_hat = diffusion.predict_H0(
                Ht, t, dit_out["eps_hat"], dit_out["inv_speckle_hat"],
                dit_out["impulse_conf_hat"], dit_out["impulse_val_hat"],
            )
            Y_hat = generator(H0_hat)
            running.update(Y_hat, Y_gt)

    metrics = running.compute()
    print("\n=== Evaluation Results ===")
    for k in ("f1", "iou", "overall_accuracy", "balanced_accuracy", "precision", "recall", "kappa"):
        print(f"{k:>20s}: {metrics[k]:.4f}")


if __name__ == "__main__":
    main()
