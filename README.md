# RiverBank AI | Erosion and deposition on the Tiền River

For a [team study](docs/contributions.md) in Vietnam’s Mekong Delta, I built a Sentinel-2 dataset covering **528 km²** along the Tiền River. I adapted and trained six models in PyTorch and Open-CD to map erosion and deposition from images taken a year apart.

**SNUNet-CD reached 79.31% change F1** on 268 held-out patch pairs, 9.71 percentage points ahead of FC-Siam-Diff. It also led on erosion F1 (81.83%) and deposition F1 (67.43%).

[Example predictions](#where-the-model-missed-change) · [Results and error analysis](results/README.md) · [Run the code](docs/reproducibility.md) · [Tiếng Việt](README_FIRST_VI.md)

![Test F1 for six models. SNUNet-CD leads all three columns. FC-Siam-Diff ranks second on change and last on deposition.](results/figures/v3_test_f1.svg)

Only [2.45% of valid test pixels](03_DATA_PROTOCOL/EXPECTED_DATASET_PROTOCOL.json) were labeled as change. Predicting “stable” everywhere would yield 97.55% accuracy and miss every change.

A model that mistakes deposition for erosion still gets credit for [detecting change](results/tables/benchmark_overall.csv). FC-Siam-Diff ranked second on change F1 but last on deposition (17.56%).

## Building the dataset

I aligned dry-season images on a 10 m grid using Google Earth Engine, QGIS and Python. I used Otsu thresholding on the MNDWI water index to map water each year. I labeled land → water as erosion and water → land as deposition. F1 measures agreement with these satellite-derived labels, which lack independent field validation.

| Annual composites, 2018–2026 | Six Sentinel-2 bands, 2026 |
|:---:|:---:|
| <img src="results/data/Figure_4_1_annual_sentinel2_composites.png" width="330" alt="Nine dry-season composites. Part of the river corridor is missing in 2018."> | <img src="results/data/Figure_4_2_sentinel2_six_bands_2026.png" width="560" alt="Blue, green, red, near-infrared and two shortwave infrared bands on the same grid."> |

I excluded 2018 because only **53.26%** of its pixels were valid, versus over 99% in each later year. Of the six bands shown, I kept green, red, near-infrared and both shortwave infrared bands.

| V3 split | Years | Available 256 × 256 patch pairs |
|---|---|---:|
| Training | 2019–2021 | 1,050 |
| Validation | 2022–2023 | 134 |
| Test | 2024–2026 | 268 |

I computed the [bank mask and normalization statistics](data_pipeline/README.md) from training years alone. The splits share no calendar years, though the same reaches can recur.

I trained each model for 100 epochs on a Kaggle T4. When I reversed an image pair during training, I [swapped the erosion and deposition labels](01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) to preserve the direction of change.

<details>
<summary>Data checks, loss function and validation curves</summary>

Two annotators independently assessed 166 samples, each covering one bank of a river reach over one period. They agreed on 137 (82.5%, Cohen’s κ = 0.706). This separate check measures consistency between annotators.

The [training pool](docs/dataset.md) held 1,050 pairs. The balanced list sampled 1,600 entries from 756 distinct IDs.

I implemented a [three-part loss](docs/architecture.md) combining focal loss (35%), binary Tversky loss (40%) and directional cross-entropy (25%).

![Validation scores over 100 epochs for each of the six V3 architectures](results/figures/06_validation_curves.png)

I ran each configuration once (seed 42). I selected checkpoints by averaging change F1 and the harmonic mean of erosion and deposition F1 on the validation set. SNUNet-CD peaked at [epoch 47](results/tables/validation_curves.csv).

[Dataset builder](01_FINAL_SOURCE/tools/build_opencd_dataset.py) · [Model configurations](01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/) · [Research protocol](01_FINAL_SOURCE/RESEARCH_PROTOCOL.md)

</details>

## What changed in the second test period?

![Between the two test periods, all six models gained on binary change F1 and lost on deposition F1.](results/figures/v3_period_deltas.svg)

In [2025–2026](results/tables/benchmark_by_period.csv), **all six models scored higher on change and lower on deposition** than in 2024–2025. SNUNet-CD’s change F1 rose from 67.83% to 83.47%, while deposition F1 fell from 72.87% to 55.06%.

## Retraining SNUNet-CD

![F1 before and after retraining on the same Refined test set. All three F1 measures increased by about one percentage point.](results/refined/notebook_figures/cell_30_output_02.png)

I evaluated both checkpoints on the same [248 Refined test pairs](experiments/refined_dataset/README.md). Change F1 rose from **77.26% to 78.38%** (+1.12 percentage points). The 79.31% reported for V3 uses a different set of 268 pairs.

### Where the model missed change

<p align="center">
  <img src="results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png" width="560" alt="Six Refined test pairs. The prediction follows the erosion line in row two but misses scattered deposition in row four.">
</p>

*Left to right — two false-color images, the satellite-derived reference labeled “Ground truth”, and the epoch 84 prediction. In the masks, red marks erosion, blue deposition, gray stable areas and white excluded pixels.*

**Row 2** shows a narrow erosion line that the model follows around the bend. In **row 4**, it misses several small blue patches near the middle of the reference mask.

## SNUNet V5 and the deposition trade-off

I added spectral indices, multi-scale fusion and edge guidance to [SNUNet V5](experiments/snunet_v5/README.md). For 134 patch IDs in 2025–2026, V5 scored **5.99 points higher** on deposition F1 than V3 (61.05% vs. 55.06%) and 0.59 points lower on change F1. V3 still led on the [combined score across both periods](results/README.md#did-v5-improve-deposition). The [bank masks differed](docs/dataset.md), so I can’t attribute the gap to the architecture alone.

## Reproducing the results

The [viewer](demo/README.md) displays saved results. [Inference](docs/reproducibility.md) requires input rasters and separate [weights](05_RELEASES/README.md).

[Tests and logs](docs/verification_status.md) · [Limitations](docs/limitations.md) · [Model sources](01_FINAL_SOURCE/MODEL_PROVENANCE.csv) · [References](01_FINAL_SOURCE/CITATION.bib) · [Third-party notices](01_FINAL_SOURCE/THIRD_PARTY_NOTICES.md)
