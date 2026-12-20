# RiverBank AI | Mapping erosion and deposition with Sentinel-2

I compared six models for mapping erosion and deposition from pairs of annual Sentinel-2 images. **SNUNet-CD** led the benchmark on 268 held-out patches, with **79.31% change F1**, 81.83% erosion F1 and 67.43% deposition F1.

For this [team project](docs/contributions.md), I prepared and checked the satellite data, adapted six architectures in PyTorch and Open-CD, and trained and evaluated the models on Kaggle.

## Detecting change and its direction

We labeled land turning into water as erosion and the reverse as deposition. Binary change F1 counts either transition as change, even if the model gets the direction wrong. FC-Siam-Diff ranked second on change F1 but last on deposition F1.

When [reversing an image pair](01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) during training, I also swapped the erosion and deposition labels. I selected checkpoints on validation data using the average of binary change F1 and the harmonic mean of the two directional F1 scores.

## V3 benchmark

I trained each model for 100 epochs on five-band images from 2019–2021, validated on 2022–2023 and tested on 2024–2026. River reaches can recur across years. Scores measure agreement with satellite-derived pseudo-labels at the pixel level. These labels have not been independently validated in the field.

| Model | Change F1 | Erosion F1 | Deposition F1 |
|---|---:|---:|---:|
| **SNUNet-CD** | **0.7931** | **0.8183** | **0.6743** |
| FC-Siam-Diff | 0.6960 | 0.5425 | 0.1756 |
| ChangeFormer MIT-B0 | 0.6703 | 0.7012 | 0.5119 |
| TinyCD-MS3 | 0.6655 | 0.7108 | 0.4888 |
| BIT | 0.6379 | 0.6781 | 0.4619 |
| FC-EF | 0.5290 | 0.5389 | 0.4928 |

From [2024–2025 to 2025–2026](results/README.md), change F1 increased for all six models while deposition F1 decreased for all six.

[Full metrics](results/tables/benchmark_overall.csv) · [Training curves](results/figures/06_validation_curves.png) · [Model configurations](01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/) · [Evaluation protocol](01_FINAL_SOURCE/RESEARCH_PROTOCOL.md)

## Follow-up experiments

On the same [248 Refined test patches](experiments/refined_dataset/README.md), the original SNUNet-CD checkpoint scored 77.26% change F1. The retrained model reached 78.38%.

For [SNUNet V5](experiments/snunet_v5/README.md), I added spectral indices and multi-scale feature fusion. Across 134 patch IDs in 2025–2026, V5 scored higher than V3 on deposition F1 (61.05% vs. 55.06%) and lower on change F1 (82.88% vs. 83.47%). The [riverbank masks differed](docs/dataset.md), so the comparison cannot isolate the effect of the architecture.

### Predictions from SNUNet-CD Refined, epoch 84

![Six test patches showing two Sentinel-2 observations, the reference mask and the Refined SNUNet-CD prediction](results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png)

*The first two columns show false-color images one year apart. “Ground truth” denotes the satellite-derived pseudo-label. Red marks erosion, blue deposition, gray stable areas and white excluded pixels.*

## Code and data

[Dataset builder](01_FINAL_SOURCE/tools/build_opencd_dataset.py) · [Model design](docs/architecture.md) · [Tests and data checks](docs/verification_status.md) · [Run the code](docs/reproducibility.md) · [Tiếng Việt](README_FIRST_VI.md)

The [results viewer](demo/README.md) reads saved figures and tables. Inference requires separate [weights](05_RELEASES/README.md) and input rasters. See [limitations](docs/limitations.md) for data coverage and intended use.

[Model sources](01_FINAL_SOURCE/MODEL_PROVENANCE.csv) · [References](01_FINAL_SOURCE/CITATION.bib) · [Third-party notices](01_FINAL_SOURCE/THIRD_PARTY_NOTICES.md)
