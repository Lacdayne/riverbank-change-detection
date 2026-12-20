---
library_name: pytorch
tags:
- remote-sensing
- change-detection
- semantic-segmentation
- sentinel-2
- geospatial
---

# RiverBank SNUNet-CD V3

## Model description

SNUNet-CD (`SNUNet_ECAM`, base channel 16, FCN head) adapted via Open-CD to five bands per time point and three classes. It was selected at epoch 47 using the validation selection score. The model is retrospective pixel-level change detection for paired Sentinel-2 imagery, not an early-warning predictor.

## Inputs and outputs

Inputs: 256×256 five-band GeoTIFF patches in Green, Red, NIR, SWIR1, SWIR2 order, float32 scaled reflectance; paired observations on the same grid. Use the frozen config and training mean/std. Classes: 0 stable, 1 erosion, 2 deposition; 255 is evaluation ignore. The demo uses the supplied reference-label evaluation mask; the three prepared example pairs belong to the available original-data variant.

## Recorded evaluation

| Metric | Recorded V3 test result |
|---|---:|
| Binary change F1 | 0.7931 |
| Erosion F1 | 0.8183 |
| Deposition F1 | 0.6743 |
| Selection score | 0.7663 |

The 268 test patches are drawn from 2024–2025 and 2025–2026. Labels are pseudo-labels, not independently validated ground truth. Single seed 42. Test results are reported from the original project, not a new run by the packager. A new raw-data audit found 248 instead of 268 test patches in the available original rebuild and a different bank-zone; exact historical reproduction is not established. See the source repository dataset audit.

## How to use

This is a custom Open-CD checkpoint, not a Transformers AutoModel. The trusted original ZIP and frozen config are required by the source repository's `demo/inference.py`; follow the GitHub reproduction instructions. The `.pth` file alone is not a complete standalone model. Add the actual public source repository, dataset documentation and release links before publishing this Model Card. Never load untrusted pickle-based weights.

## Limitations and licensing

Requires temporally aligned multispectral inputs and the correct preprocessing. Performance outside the benchmark region and protocol is unverified. Not intended for disaster warnings or safety-critical decisions. The owner must confirm redistribution rights, author attribution and applicable license before publishing the model. The underlying Open-CD framework has its own Apache-2.0 license; project weights and dataset rights are separate.
