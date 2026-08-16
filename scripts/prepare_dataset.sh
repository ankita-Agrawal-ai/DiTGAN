#!/usr/bin/env bash
# Preprocess raw Sentinel-1/Sentinel-2 scenes for each flood-prone region into
# patch datasets, matching Supplementary Table S1.
set -e
cd "$(dirname "$0")/.."

REGIONS=("Assam" "Odisha" "Kerala" "Haryana" "East_Rajasthan")
RAW_ROOT=${1:-data_raw}
OUT_ROOT=${2:-data/patches}

for region in "${REGIONS[@]}"; do
  echo "Processing region: ${region}"
  python -m src.data.preprocessing \
    --input_dir "${RAW_ROOT}/${region}" \
    --output_dir "${OUT_ROOT}/${region}" \
    --patch_size 50 \
    --augment
done
