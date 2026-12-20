# Data and split design

## From annual images to patches

Eight annual Sentinel-2 composites cover 2019–2026. Seven raster masks describe consecutive year pairs. The 2018 image had insufficient coverage, so the 2018–2019 pair was excluded. The rasters share a 4,683 × 5,324 grid in EPSG:32648 with 10 m pixels.

The [data preparation workflow](../data_pipeline/README.md) produced the annual imagery and pseudo-labels. The [Open-CD builder](../01_FINAL_SOURCE/tools/build_opencd_dataset.py) cuts paired patches directly from those rasters. The V3 model inputs use Sentinel-2 only. The separate Sentinel-1 experiments and exported patch lists in the Colab references are outside this input pipeline.

For each date the builder drops Blue, keeps Green, Red, NIR, SWIR1 and SWIR2, and scales reflectance by 0.0001. Water masks derived from MNDWI and Otsu thresholding define the following targets.

| Raw label | Meaning | Model target |
|---|---|---|
| 0 or 1 | Stable land or water | 0 |
| 2 | Land to water (erosion) | 1 |
| 3 | Water to land (deposition) | 2 |
| 255, invalid observation or outside the analysis mask | Excluded from loss and metrics | 255 |

## Temporal split

| Split | Annual pairs | V3 patches | Patches in the rebuild |
|---|---|---:|---:|
| Training | 2019–2020, 2020–2021 | 1,050 | 1,002 |
| Validation | 2022–2023 | 134 | 124 |
| Test | 2024–2025, 2025–2026 | 268 | 248 |

Omitting 2021–2022 and 2023–2024 keeps calendar years disjoint. The same river reaches can appear across splits. The 2026 label does not establish a full year of observations.

The [bank mask](../01_FINAL_SOURCE/tools/build_train_only_bank_zone.py) uses water boundaries from the training period with 30 pixels of dilation. Training pixels alone determine normalization. Patches are 256 × 256 with strides of 128 during training and 256 during evaluation. Each patch needs at least 75% valid pixels and 5% analysis coverage.

The [balanced training list](../03_DATA_PROTOCOL/canonical_splits/train_v3_balanced.txt) contains 1,600 entries sampled from 756 distinct IDs. The larger training pool contains 1,050 unique patches.

## Why the rebuilt split differs

The 15 original files matched the [upload manifest](../03_DATA_PROTOCOL/manifests/original_2019_2026.json) by size and SHA-256. Rebuilding the bank mask yielded 3,845,672 pixels, compared with 3,931,686 in the original V3 protocol. The rebuilt mask matches the saved V5 mask pixel for pixel. The cause of the difference from V3 remains unresolved.

The [audit](../03_DATA_PROTOCOL/dataset_verification/original_raw_verification.json) found 48 missing training IDs, 10 validation IDs and 20 test IDs, with no extra IDs. The original V5 run regenerated these 78 patches. Identical filenames alone cannot establish identical evaluation pixels.

The rebuild matches the Refined split sizes, class counts and training normalization statistics. The full Refined rasters were unavailable for a direct comparison. The [Refined file selection record](../03_DATA_PROTOCOL/manifests/refined_selection_plan.json) identifies the directories used for training.

For a new evaluation, record the dataset version and input hashes. Keep results from a different mask separate from the V3 benchmark. See [reproduction steps](reproducibility.md).
