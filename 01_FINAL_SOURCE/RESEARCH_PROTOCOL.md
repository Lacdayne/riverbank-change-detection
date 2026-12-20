# Research Protocol: VMD RiverBank Open-CD V3

## 1. Research question and scope

Compare six adapted deep-learning change-detection architectures on a common
multitemporal Sentinel-2 benchmark for pixel-level classification of stable
areas, riverbank erosion and deposition. The task is retrospective detection of
changes between two observations, not prediction of future erosion.

Reach-level aggregation, hotspot analysis and future risk forecasting are
potential downstream applications; the V3 benchmark does not establish their
performance.

## 2. Data and label interpretation

The source data contain annual Sentinel-2 composites for 2019–2026 (six bands:
Blue, Green, Red, NIR, SWIR1, SWIR2) and pseudo-label rasters for consecutive
annual pairs. The 2018–2019 pair is excluded from the V3 benchmark due to
insufficient coverage. The benchmark uses:

- Image A: Green, Red, NIR, SWIR1, SWIR2 at year `t`.
- Image B: the same five bands at year `t+1`.
- Reflectance scaling: `0.0001`; derived images are stored as `float32`.
- Source labels: `0=stable land`, `1=stable water`, `2=erosion`,
  `3=deposition`, `255=ignore`.
- Model labels: `0=stable` (both stable land and stable water),
  `1=erosion` (land to water), `2=deposition` (water to land), `255=ignore`.

Pseudo-labels are derived from MNDWI/Otsu and riverbank processing. Metrics
therefore measure agreement with these labels, not independently verified
physical erosion or deposition. Missing observations are not treated as stable.
Pixels with invalid/nodata observations in either image, or outside the
analysis mask, receive label `255` and are excluded from the loss and metrics.
The loader uses training means to fill invalid input values. The input nodata
setting in the canonical preparation script is `0`.

### Train-only bank zone and patch generation

The analysis mask is built from the two training-period labels (2019–2020 and
2020–2021), using water boundaries and a 30-pixel dilation (approximately
300 m at 10 m resolution). It contains 3,931,686 pixels in the canonical dataset.

| Setting | V3 value |
|---|---:|
| Patch size | 256 × 256 |
| Training stride | 128 |
| Validation/test stride | 256 |
| Minimum valid ratio | 0.75 |
| Minimum analysis coverage | 0.05 |
| Unique training patches | 1,050 |
| Validation patches | 134 |
| Test patches | 268 |
| Entries in balanced training list | 1,600 |

The canonical balanced list contains 1,600 entries drawn from 756 distinct
training patch IDs (a subset of the 1,050 available training patches); entries
are repeated. These counts are not interchangeable. Normalization statistics are computed only from valid
training pixels, pooling observations A and B. The exact statistics and patch
lists are retained in `../03_DATA_PROTOCOL/`. The canonical preparation script
checks the bank-zone pixel count and patch IDs; these checks do not constitute
a cryptographic verification of the original raster contents.

## 3. Temporal evaluation protocol

No calendar year is shared between training, validation and test sets.
Boundary pairs are excluded to avoid overlapping annual observations across
splits.

| Annual pair | Assignment |
|---|---|
| 2019–2020 | Train |
| 2020–2021 | Train |
| 2021–2022 | Drop boundary |
| 2022–2023 | Validation |
| 2023–2024 | Drop boundary |
| 2024–2025 | Test |
| 2025–2026 | Test |

This protocol reduces temporal leakage. It does not establish geographic
independence: different splits may cover the same river reaches. The 2026
composite's acquisition window and coverage should be documented with the
source dataset; the year label alone does not establish full-year coverage.

## 4. Models

| Model | V3 implementation |
|---|---|
| FC-EF | Open-CD FC_EF; early fusion of two five-band images (10 channels) |
| FC-Siam-Diff | Open-CD FC_Siam_diff; five bands per date |
| SNUNet-CD | Open-CD SNUNet_ECAM; five-band input and three-class FCN head |
| BIT | ResNetV1c-18, feature fusion and BIT head; five-band input |
| ChangeFormer MIT-B0 | Open-CD Siamese MixVisionTransformer/SegFormer variant; not a paper-exact ChangeFormerV6 reproduction |
| TinyCD-MS3 | TinyCD adapted for five input bands and three output classes |

The six architectures use three output classes and the same V3 benchmark
protocol. They are adaptations of existing architectures, not six novel
architectures. See `MODEL_PROVENANCE.csv`, `CITATION.bib` and
`THIRD_PARTY_NOTICES.md` for attribution. STANet is excluded from this primary
benchmark because converting its binary distance-based objective into the
three-class directional task would require more substantial modifications.

## 5. Training protocol

All six frozen V3 configurations use the same dataset splits, five-band
normalization, balanced training list, augmentation policy, hierarchical loss,
optimizer, learning-rate schedule and 100-epoch budget. No RGB photometric
augmentation or pretrained RGB weights are used in these runs.

Training augmentation: `RandomTemporalSwapPair` (probability 0.5), which swaps
A/B and erosion/deposition labels together; horizontal/vertical random flip
(probability 0.5); and paired 90-degree rotations (probability 0.5).

| Setting | V3 value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate / weight decay | 1e-4 / 1e-4 |
| Warm-up | LinearLR, first 2 epochs, start factor 0.1 |
| Scheduler | CosineAnnealingLR, remaining 98 epochs, eta_min 1e-6 |
| Epoch budget | 100 per model |
| Batch size | 4 for SNUNet-CD and ChangeFormer MIT-B0; 8 for the other four |
| Precision | AMP with dynamic loss scaling |
| Gradient clipping | max norm 1.0 |
| Validation | Every epoch |
| Random seed | 42 |
| Deterministic mode | False; cuDNN benchmark enabled |
| Hardware | One NVIDIA Tesla T4 GPU on Kaggle |

Batch size differs by architecture; the number of optimizer updates per epoch
is consequently not identical. This is a shared-protocol benchmark rather than
an equal-compute or perfectly controlled architecture comparison.

### Hierarchical loss

The frozen configs explicitly set the following values (some defaults in the
loss class differ; the config values govern these experiments).

`L = 0.35 * L_focal + 0.40 * L_change_tversky + 0.25 * L_direction_ce`

- Multiclass focal: gamma 2, class alpha `(0.2, 1.0, 1.0)`.
- Binary change Tversky: alpha 0.55 (false positives), beta 0.45 (false
  negatives), smooth 1. Erosion and deposition probabilities are pooled.
- Direction cross-entropy: computed only on valid erosion/deposition target
  pixels, using the two directional logits.

Ignore pixels are excluded from all three terms. This replaces the earlier
weighted-cross-entropy protocol; inverse-frequency class weights retained in
training statistics are not the V3 loss weights.

## 6. Evaluation and checkpoint selection

The custom `RiverBankSelectionMetric` aggregates a three-class confusion matrix
across evaluated patches, excluding ignored pixels. It reports class-wise F1
and IoU, overall accuracy, macro-F1, directional macro-F1, directional harmonic
mean, and binary change precision, recall and F1. The configs also use the
MMSegmentation IoU metric. For binary change, erosion and deposition are pooled
into one change class; confusing their directions can still count as detecting
change correctly.

`H_dir = 2 * F1_erosion * F1_deposition / (F1_erosion + F1_deposition)`

`Score_selection = 0.50 * F1_change + 0.50 * H_dir`

The harmonic mean is zero if its denominator is zero. Checkpoints are selected
using the maximum validation `rb/Score_selection`, not the test set. Test
metrics are then reported on the held-out temporal periods and overall pooled
test set. Overall scores are not arithmetic averages of the two period scores.
Overall accuracy is secondary because stable pixels dominate.

## 7. Recorded V3 results

These are the rounded, saved results in `MODEL_REGISTRY_FINAL.json`, not newly
computed measurements. The evaluation target is pseudo-label agreement.

| Model | Best epoch | F1 change | F1 erosion | F1 deposition | Selection score |
|---|---:|---:|---:|---:|---:|
| SNUNet-CD | 47 | 0.7931 | 0.8183 | 0.6743 | 0.7663 |
| ChangeFormer MIT-B0 | 71 | 0.6703 | 0.7012 | 0.5119 | 0.6311 |
| TinyCD-MS3 | 75 | 0.6655 | 0.7108 | 0.4888 | 0.6224 |
| BIT | 59 | 0.6379 | 0.6781 | 0.4619 | 0.5937 |
| FC-EF | 49 | 0.5290 | 0.5389 | 0.4928 | 0.5219 |
| FC-Siam-Diff | 77 | 0.6960 | 0.5425 | 0.1756 | 0.4807 |

SNUNet-CD has the highest recorded selection score among the six V3 runs.
FC-Siam-Diff demonstrates why binary F1 alone is insufficient: its deposition
F1 is relatively low despite a higher binary change F1 than several models.

The recorded benchmark is single-seed (42). Multiple seeds (e.g., 42, 123,
2026), mean/standard deviation, parameter counts, controlled training/inference
latency and peak VRAM are recommended follow-up evaluations, not completed
results reported by this registry. Do not mix V5 or refined-dataset results
into the V3 ranking without verifying a common evaluation protocol.

## 8. Reproducibility

Use the frozen V3 configs under `overlay/projects/vmd_riverbank/configs/v3/`.
The original environment is described in `../02_ENVIRONMENT/environment_spec.json`
(Python 3.10.20, PyTorch 2.1.2+cu118, Open-CD v1.1.0).

From the bundle root, follow `../README_FIRST_VI.md` and the Kaggle notebook:

1. Run `02_ENVIRONMENT/setup_kaggle_exact.sh`.
2. Run `03_DATA_PROTOCOL/prepare_dataset_strict.py` and
   `03_DATA_PROTOCOL/verify_canonical_dataset.py` with the configured Python.
3. Run `04_RUN/smoke_test.sh`.
4. Place the original six checkpoint ZIP files in `05_RELEASES/`, and run
   `04_RUN/test_official_checkpoints.py --periods overall 2024_2025 2025_2026`.
5. Optionally train again with `04_RUN/train_all.sh`.

A noncanonical variant (`--allow-variant`) must not be reported as an exact
reproduction of the V3 benchmark. Re-training can differ numerically because
GPU operations are not fully deterministic. Plot regeneration from the saved
registry is separate from checkpoint evaluation; it does not run inference.

## 9. Limitations and future work

- Pseudo-label agreement is not independent ground-truth or field validation.
  A separately annotated gold test set, blinded double annotation and
  adjudication are recommended for stronger conclusions.
- The train-only bank zone restricts the evaluated area. Generalization beyond
  that zone, to other reaches or to different acquisition conditions is untested.
- Overlapping training patches and a single seed limit statistical conclusions.
- A future reach-level forecasting study would use pre-cutoff features to
  estimate erosion probability in the following 1–3 years, with its own
  temporal holdout and no post-cutoff information. This is not a capability
  demonstrated by V3.
- The project is for research and technical demonstration, not operational
  early warning or safety-critical decisions.
