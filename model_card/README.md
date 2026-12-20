---
library_name: pytorch
tags:
- remote-sensing
- change-detection
- semantic-segmentation
- sentinel-2
- geospatial
---

# SNUNet-CD for riverbank change detection

The V3 model compares two aligned Sentinel-2 images and assigns each valid pixel to stable, erosion or deposition. The Open-CD implementation uses an SNUNet_ECAM backbone with 16 base channels and an FCN head. Validation selected the checkpoint at epoch 47.

## Inputs

Each date supplies a 256 × 256 float32 GeoTIFF with Green, Red, NIR, SWIR1 and SWIR2 reflectance bands. The [configuration](../01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/snunet_v3b_precision_balanced.py) specifies training means and standard deviations. Target values are 0 for stable, 1 for erosion, 2 for deposition and 255 for excluded pixels.

## Evaluation

On 268 V3 test patches from 2024–2025 and 2025–2026, binary change F1 was **0.7931**. Erosion F1 was 0.8183 and deposition F1 was 0.6743. These scores measure agreement with satellite-derived pseudo-labels for one training seed. The [data audit](../docs/dataset.md) explains why a later rebuild yielded 248 test patches.

## Intended use

Use the model to study changes between observed dates. Its accuracy on new river systems and against field surveys is unknown. It cannot forecast future erosion.

[Inference](../demo/README.md) requires an external checkpoint and the Open-CD environment. See [model attribution](../01_FINAL_SOURCE/MODEL_PROVENANCE.csv) and [third-party notices](../01_FINAL_SOURCE/THIRD_PARTY_NOTICES.md).
