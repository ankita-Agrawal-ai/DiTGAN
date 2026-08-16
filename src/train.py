"""
DiTGAN Training Script
========================
Implements the two-stage training procedure of Section II-D:

  1. Diffusion warm-up: train the Diffusion Transformer with the aggregated
     JSD loss (Eq. 13) over Gaussian/speckle/impulse branches.
  2. Joint training: alternate segmentation generator/discriminator updates
     (Eq. 25-26) with diffusion updates that additionally receive
     adversarial feedback from the segmentation discriminator (Eq. 24).

Usage:
    python -m src.train --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.dataset import build_dataloader
from src.losses.adversarial import (discriminator_loss, generator_adversarial_loss,
                                     segmentation_pixel_loss)
from src.losses.graph_laplacian import graph_laplacian_loss
from src.losses.jsd_loss import multi_noise_jsd_loss
from src.models.diffusion import MultiNoiseDiffusion, NoiseFieldConfig
from src.models.dit import DiffusionTransformer
from src.models.segmentation_gan import SegmentationDiscriminator, SegmentationGenerator
from src.utils.metrics import RunningMetrics


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_models(cfg: dict, device: torch.device):
    dit = DiffusionTransformer(
        img_size=cfg["data"]["patch_size"],
        in_channels=cfg["data"]["in_channels"],
        patch_size=cfg["dit"]["patch_embed_size"],
        hidden_dim=cfg["dit"]["hidden_dim"],
        depth=cfg["dit"]["depth"],
        num_heads=cfg["dit"]["num_heads"],
        mlp_ratio=cfg["dit"]["mlp_ratio"],
        dropout=cfg["dit"]["dropout"],
    ).to(device)

    generator = SegmentationGenerator(
        in_channels=cfg["data"]["in_channels"],
        base_channels=cfg["segmentation_gan"]["generator_base_channels"],
    ).to(device)

    discriminator = SegmentationDiscriminator(
        base_channels=cfg["segmentation_gan"]["discriminator_base_channels"],
        use_spectral_norm=cfg["segmentation_gan"]["use_spectral_norm"],
    ).to(device)

    diffusion = MultiNoiseDiffusion(
        timesteps=cfg["diffusion"]["timesteps"],
        beta_start=cfg["diffusion"]["beta_start"],
        beta_end=cfg["diffusion"]["beta_end"],
        schedule=cfg["diffusion"]["schedule"],
        noise_cfg=NoiseFieldConfig(
            speckle_sigma=cfg["diffusion"]["speckle_sigma"],
            impulse_prob=cfg["diffusion"]["impulse_prob"],
        ),
        device=device,
    )

    return dit, generator, discriminator, diffusion


def diffusion_targets(aux: dict, H0: torch.Tensor):
    """Ground-truth targets for the per-noise-type JSD loss (Eq. 12-13)."""
    return {
        "gaussian": aux["eps"],
        "speckle": 1.0 / aux["M_1t"].clamp_min(1e-3),
        "impulse": (aux["S_1t"] < 0.5).float(),
    }


def diffusion_predictions(dit_out: dict):
    return {
        "gaussian": dit_out["eps_hat"],
        "speckle": dit_out["inv_speckle_hat"],
        "impulse": dit_out["impulse_conf_hat"],
    }


def train_one_epoch(epoch, cfg, dit, generator, discriminator, diffusion,
                     loader, opt_dit, opt_g, opt_d, device, writer, joint_stage: bool):
    dit.train()
    generator.train()
    discriminator.train()

    loss_w = cfg["loss"]
    running = RunningMetrics()
    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)

    for step, batch in enumerate(pbar):
        H0 = batch["H0"].to(device)
        Y_gt = batch["Y"].to(device)
        B = H0.shape[0]

        t = diffusion.sample_timesteps(B)
        Ht, aux = diffusion.q_sample(H0, t)

        # ---------------- Diffusion Transformer update ---------------- #
        opt_dit.zero_grad()
        dit_out = dit(Ht, t)
        pred = diffusion_predictions(dit_out)
        target = diffusion_targets(aux, H0)
        jsd_weights = {"gaussian": loss_w["lambda_gaussian"],
                       "speckle": loss_w["lambda_speckle"],
                       "impulse": loss_w["lambda_impulse"]}
        loss_jsd = multi_noise_jsd_loss(pred, target, jsd_weights)

        H0_hat = diffusion.predict_H0(
            Ht, t, dit_out["eps_hat"], dit_out["inv_speckle_hat"],
            dit_out["impulse_conf_hat"], dit_out["impulse_val_hat"],
        )

        loss_denoise = loss_jsd
        if joint_stage:
            with torch.no_grad():
                Y_hat_detached = generator(H0_hat)
            d_fake_for_denoise = discriminator(Y_hat_detached)
            loss_denoise = loss_jsd + loss_w["lambda_denoise_adv"] * generator_adversarial_loss(d_fake_for_denoise)

        loss_denoise.backward()
        nn.utils.clip_grad_norm_(dit.parameters(), cfg["training"]["grad_clip"])
        opt_dit.step()

        metrics_log = {"loss/jsd": loss_jsd.item(), "loss/denoise": loss_denoise.item()}

        # ---------------- Segmentation GAN update ---------------- #
        if joint_stage:
            H0_hat_detached = H0_hat.detach()

            # Discriminator step
            opt_d.zero_grad()
            Y_hat = generator(H0_hat_detached)
            d_real = discriminator(Y_gt)
            d_fake = discriminator(Y_hat.detach())
            loss_d = discriminator_loss(d_real, d_fake)
            loss_d.backward()
            opt_d.step()

            # Generator step
            opt_g.zero_grad()
            Y_hat = generator(H0_hat_detached)
            d_fake_g = discriminator(Y_hat)
            loss_adv = generator_adversarial_loss(d_fake_g)
            loss_gl = graph_laplacian_loss(H0_hat_detached, Y_hat, Y_gt,
                                            sigma=loss_w["graph_sigma"])
            loss_pixel = segmentation_pixel_loss(Y_hat, Y_gt)
            loss_g = loss_w["lambda_seg_adv"] * loss_adv + loss_w["gamma_graph_laplacian"] * loss_gl + loss_pixel
            loss_g.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), cfg["training"]["grad_clip"])
            opt_g.step()

            running.update(Y_hat.detach(), Y_gt)
            metrics_log.update({
                "loss/d": loss_d.item(), "loss/g_adv": loss_adv.item(),
                "loss/g_gl": loss_gl.item(), "loss/g_pixel": loss_pixel.item(),
            })

        global_step = epoch * len(loader) + step
        for k, v in metrics_log.items():
            writer.add_scalar(k, v, global_step)
        pbar.set_postfix({k.split("/")[-1]: f"{v:.4f}" for k, v in metrics_log.items()})

    if joint_stage:
        epoch_metrics = running.compute()
        for k, v in epoch_metrics.items():
            writer.add_scalar(f"train_epoch/{k}", v, epoch)
        return epoch_metrics
    return {}


@torch.no_grad()
def validate(dit, generator, diffusion, loader, device, writer, epoch):
    dit.eval()
    generator.eval()
    running = RunningMetrics()

    for batch in loader:
        H0 = batch["H0"].to(device)
        Y_gt = batch["Y"].to(device)
        B = H0.shape[0]

        t = torch.randint(0, diffusion.T // 4, (B,), device=device)  # low-noise regime for eval
        Ht, aux = diffusion.q_sample(H0, t)
        dit_out = dit(Ht, t)
        H0_hat = diffusion.predict_H0(
            Ht, t, dit_out["eps_hat"], dit_out["inv_speckle_hat"],
            dit_out["impulse_conf_hat"], dit_out["impulse_val_hat"],
        )
        Y_hat = generator(H0_hat)
        running.update(Y_hat, Y_gt)

    metrics = running.compute()
    for k, v in metrics.items():
        writer.add_scalar(f"val/{k}", v, epoch)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg["training"]["checkpoint_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=cfg["training"]["log_dir"])

    train_loader = build_dataloader(cfg["data"]["train_dir"], cfg["data"]["batch_size"],
                                     shuffle=True, num_workers=cfg["data"]["num_workers"])
    val_loader = build_dataloader(cfg["data"]["val_dir"], cfg["data"]["batch_size"],
                                   shuffle=False, num_workers=cfg["data"]["num_workers"])

    dit, generator, discriminator, diffusion = build_models(cfg, device)

    opt_dit = torch.optim.Adam(dit.parameters(), lr=cfg["training"]["lr_dit"],
                                betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]),
                                weight_decay=cfg["training"]["weight_decay"])
    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg["training"]["lr_generator"],
                              betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg["training"]["lr_discriminator"],
                              betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]))

    start_epoch = 0
    best_f1 = 0.0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        dit.load_state_dict(ckpt["dit"])
        generator.load_state_dict(ckpt["generator"])
        discriminator.load_state_dict(ckpt["discriminator"])
        opt_dit.load_state_dict(ckpt["opt_dit"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    warmup = cfg["training"]["diffusion_warmup_epochs"]

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        joint_stage = epoch >= warmup
        train_one_epoch(epoch, cfg, dit, generator, discriminator, diffusion,
                         train_loader, opt_dit, opt_g, opt_d, device, writer, joint_stage)

        if joint_stage:
            val_metrics = validate(dit, generator, diffusion, val_loader, device, writer, epoch)
            print(f"[Epoch {epoch}] val F1={val_metrics['f1']:.4f} IoU={val_metrics['iou']:.4f}")

            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                torch.save({
                    "epoch": epoch, "dit": dit.state_dict(), "generator": generator.state_dict(),
                    "discriminator": discriminator.state_dict(), "opt_dit": opt_dit.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "best_f1": best_f1,
                    "config": cfg,
                }, os.path.join(cfg["training"]["checkpoint_dir"], "ditgan_best.pt"))

        if epoch % cfg["training"]["save_every"] == 0:
            torch.save({
                "epoch": epoch, "dit": dit.state_dict(), "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(), "opt_dit": opt_dit.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "best_f1": best_f1,
                "config": cfg,
            }, os.path.join(cfg["training"]["checkpoint_dir"], f"ditgan_epoch{epoch}.pt"))

    writer.close()


if __name__ == "__main__":
    main()
