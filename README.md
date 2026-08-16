# DiTGAN: A Generalized Diffusion Transformer Framework for Heterogeneous Noise Modeling in Multi-Modal Satellite Imagery for Flood Mapping

Official PyTorch implementation of **DiTGAN**, a unified diffusion-transformer-guided
adversarial framework for multi-modal (Sentinel-1 SAR + Sentinel-2 optical) flood
inundation mapping under heterogeneous noise (Gaussian, speckle, impulsive, mixed).

This repository implements:

- **Multi-Noise Forward Diffusion** — a generalized forward process that unifies additive
  Gaussian, multiplicative speckle, and sparse impulsive corruption (`src/models/diffusion.py`),
  matching Eqs. (1)–(5) and Theorems 1–3 of the paper.
- **Diffusion Transformer (DiT)** — a patch-based transformer with sinusoidal time
  conditioning and self-attention that jointly predicts the Gaussian noise, inverse
  speckle field, and impulsive confidence map for each modality (`src/models/dit.py`).
- **GAN-based Segmentation Head** — a conditional adversarial segmentation generator +
  discriminator operating on the denoised multi-modal representation (`src/models/segmentation_gan.py`).
- **Graph Laplacian Boundary Regularization** — an implicit 8-connected pixel graph with
  a JS-divergence-consistent boundary-aware smoothing term (`src/losses/graph_laplacian.py`).
- **Jensen–Shannon Divergence Diffusion Loss** — per-noise-type JSD loss aggregated across
  Gaussian / speckle / impulsive channels (`src/losses/jsd_loss.py`).
- **Data pipeline** — NDWI computation from Sentinel-2, VH extraction from Sentinel-1,
  co-registration, patch extraction (50×50 @ 10 m), and augmentation (`src/data/`).
- **Evaluation** — F1, IoU, Overall Accuracy, Balanced Accuracy, Precision, Recall, Cohen's Kappa
  (`src/utils/metrics.py`).

## Repository Structure

```
DiTGAN-FloodMapping/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
├── configs/
│   └── default.yaml
├── src/
│   ├── models/
│   │   ├── diffusion.py          # Multi-noise forward/reverse diffusion (Sec II-A)
│   │   ├── dit.py                # Diffusion Transformer backbone
│   │   └── segmentation_gan.py   # Generator + Discriminator (Sec II-B)
│   ├── losses/
│   │   ├── jsd_loss.py           # Jensen-Shannon divergence diffusion loss
│   │   ├── graph_laplacian.py    # Boundary-aware graph Laplacian regularizer
│   │   └── adversarial.py        # BCE-based adversarial losses
│   ├── data/
│   │   ├── dataset.py            # PyTorch Dataset for SAR/optical patches
│   │   └── preprocessing.py      # NDWI, co-registration, patch extraction, augmentation
│   ├── utils/
│   │   ├── metrics.py            # F1, IoU, OA, BA, Precision, Recall, Kappa
│   │   └── noise.py              # Noise-field samplers used by the forward process
│   ├── train.py                  # End-to-end training loop (Eq. 24-26)
│   ├── evaluate.py               # Evaluation on curated / benchmark datasets
│   └── inference.py              # Single-patch / full-scene inference
├── scripts/
│   ├── prepare_dataset.sh
│   └── run_train.sh
└── assets/
    └── architecture.png          # (placeholder) add Fig. 1 / Fig. 2 diagrams here
```

## Installation

```bash
git clone https://github.com/<your-username>/DiTGAN-FloodMapping.git
cd DiTGAN-FloodMapping
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Data Preparation

Organize raw Sentinel-1 (VH, GRD) and Sentinel-2 (SR, harmonized) scenes as:

```
data_raw/
├── region_name/
│   ├── sentinel1_vh.tif
│   ├── sentinel2_green.tif
│   ├── sentinel2_nir.tif
│   └── flood_mask.tif        # binary ground truth (1 = flood, 0 = non-flood)
```

Then run:

```bash
python -m src.data.preprocessing \
    --input_dir data_raw/region_name \
    --output_dir data/patches/region_name \
    --patch_size 50 \
    --augment
```

This computes NDWI, co-registers the two modalities, stacks them into a 2-channel patch
tensor `H ∈ R^{k×k×2}`, and writes train/val/test splits following Table S1 of the paper.

## Training

```bash
python -m src.train --config configs/default.yaml
```

Key stages, matching the paper's objective (Eq. 24–26):

1. **Diffusion pretraining** — the DiT is trained with the aggregated JSD loss
   `L_JSD^total` over Gaussian / speckle / impulsive branches, optionally warmed up with
   MSE.
2. **Joint diffusion + segmentation** — the DiT and the GAN segmentation generator /
   discriminator are trained jointly. The generator loss combines adversarial loss and
   the boundary-aware graph-Laplacian regularizer (`λ_adv^seg · L_adv + γ_GL · L_GL`), and
   segmentation-discriminator feedback is propagated back into the diffusion loss
   (`L_Denoise = L_JSD^total + λ_adv^Denoise · L_adv`).

## Evaluation

```bash
python -m src.evaluate \
    --config configs/default.yaml \
    --checkpoint checkpoints/ditgan_best.pt \
    --dataset_dir data/patches/Odisha/test
```

Reports F1, IoU (primary metrics) plus OA, BA, Precision, Recall, and Cohen's Kappa.

## Inference on a New Scene

```bash
python -m src.inference \
    --checkpoint checkpoints/ditgan_best.pt \
    --sentinel1 path/to/vh.tif \
    --sentinel2_green path/to/green.tif \
    --sentinel2_nir path/to/nir.tif \
    --output flood_mask_pred.tif
```

## Citation

If you use this code, please cite:

```bibtex
@article{agrawal2026ditgan,
  title   = {A Generalized Diffusion Transformer Framework for Heterogeneous Noise
             Modeling in Multi-Modal Satellite Imagery for Flood Mapping},
  author  = {Agrawal, A. and Raman, B. and Khan, A.},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
