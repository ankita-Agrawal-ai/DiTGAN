"""
Minimal smoke test: verifies the diffusion process, DiT, segmentation GAN,
and loss functions run end-to-end on random tensors without shape errors.

Run with:  python -m tests.smoke_test
"""

import torch

from src.losses.adversarial import discriminator_loss, generator_adversarial_loss
from src.losses.graph_laplacian import graph_laplacian_loss
from src.losses.jsd_loss import multi_noise_jsd_loss
from src.models.diffusion import MultiNoiseDiffusion, NoiseFieldConfig
from src.models.dit import DiffusionTransformer
from src.models.segmentation_gan import SegmentationDiscriminator, SegmentationGenerator


def main():
    device = torch.device("cpu")
    B, C, P = 2, 2, 50

    H0 = torch.rand(B, C, P, P, device=device)
    Y_gt = torch.randint(0, 2, (B, 1, P, P), device=device).float()

    diffusion = MultiNoiseDiffusion(timesteps=50, device=device,
                                     noise_cfg=NoiseFieldConfig(speckle_sigma=0.1, impulse_prob=0.05))
    t = diffusion.sample_timesteps(B)
    Ht, aux = diffusion.q_sample(H0, t)
    assert Ht.shape == H0.shape
    print("[OK] forward diffusion q_sample:", Ht.shape)

    dit = DiffusionTransformer(img_size=P, in_channels=C, patch_size=5, hidden_dim=64, depth=4, num_heads=4)
    out = dit(Ht, t)
    for k, v in out.items():
        assert v.shape == H0.shape, f"{k} shape mismatch: {v.shape}"
    print("[OK] DiffusionTransformer forward:", {k: tuple(v.shape) for k, v in out.items()})

    H0_hat = diffusion.predict_H0(Ht, t, out["eps_hat"], out["inv_speckle_hat"],
                                   out["impulse_conf_hat"], out["impulse_val_hat"])
    assert H0_hat.shape == H0.shape
    print("[OK] predict_H0:", H0_hat.shape)

    pred = {"gaussian": out["eps_hat"], "speckle": out["inv_speckle_hat"], "impulse": out["impulse_conf_hat"]}
    target = {"gaussian": aux["eps"], "speckle": 1.0 / aux["M_1t"].clamp_min(1e-3),
              "impulse": (aux["S_1t"] < 0.5).float()}
    loss_jsd = multi_noise_jsd_loss(pred, target, {"gaussian": 1.0, "speckle": 1.0, "impulse": 1.0})
    assert loss_jsd.dim() == 0
    print("[OK] multi_noise_jsd_loss:", loss_jsd.item())

    generator = SegmentationGenerator(in_channels=C, base_channels=16)
    discriminator = SegmentationDiscriminator(base_channels=16, use_spectral_norm=True)

    Y_hat = generator(H0_hat)
    assert Y_hat.shape == Y_gt.shape
    print("[OK] SegmentationGenerator forward:", Y_hat.shape)

    d_real = discriminator(Y_gt)
    d_fake = discriminator(Y_hat)
    assert d_real.shape == (B,)
    print("[OK] SegmentationDiscriminator forward:", d_real.shape)

    loss_d = discriminator_loss(d_real, d_fake)
    loss_adv = generator_adversarial_loss(d_fake)
    loss_gl = graph_laplacian_loss(H0_hat, Y_hat, Y_gt, sigma=0.5)
    print(f"[OK] loss_d={loss_d.item():.4f} loss_adv={loss_adv.item():.4f} loss_gl={loss_gl.item():.4f}")

    total_loss = loss_jsd + loss_adv + loss_gl
    total_loss.backward()
    print("[OK] backward pass through combined loss succeeded")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
