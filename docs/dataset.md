# Dataset and lineage

## Inputs

The original upload notebook identifies `halcch/vmd-riverbank-s2-no-2018-2019` (from `datav2` on Drive). Eight annual Sentinel-2 composite rasters (2019–2026) and seven consecutive-year pseudo-label rasters were supplied independently. All 15 match the supplied original SHA-256 manifest. The six source channels are Blue, Green, Red, NIR, SWIR1, SWIR2, with EPSG:32648, 10 m pixels, width 4683 and height 5324. The five-band model discards Blue; reflectance is multiplied by 0.0001. Raw labels 0 (land) and 1 (water) become 0 (stable), 2 becomes 1 (erosion), 3 becomes 2 (deposition), 255 remains ignore. Nonfinite and nodata pixels must not become stable.

The [sanitized original manifest](../03_DATA_PROTOCOL/manifests/original_2019_2026.json) retains sizes and exact hashes, not private Drive paths. Actual raw files are kept on the owner account; they are not distributed in this repository.

The refined upload notebook identifies `halcch/vmd-riverbank-s2-refined-v1`, covering the `data_tinhchinh` research folder. The recorded Refined training notebook explicitly selected `vmd_riverbank_data/composite_s2__cfg_b4b5dad7_tiled` and `vmd_riverbank_pseudo_label_rasters_s2` under that dataset. Capture the exact Kaggle version and file hashes before a new run. See [selection plan](../03_DATA_PROTOCOL/manifests/refined_selection_plan.json). The complete refined rasters and the `vrb_infra` dependency were not available to this packaging environment. The data can remain private.

## Two layers of dataset engineering

The Colab research pipeline produces annual composites, labels, QA tables, optional augmented patches and additional research data. The actual Deep Learning pipeline independently rebuilds five-band 256 × 256 Open-CD patches from annual composites and pseudo-label rasters. It does not directly consume the research pipeline's `FINAL_READY` patch CSVs or fused Sentinel-1/2 patches. The original code includes optional reach-level and early-warning research outside the personal portfolio scope. Classical ML is excluded from the owner's claimed contribution.

## Temporal evaluation

| Split | Calendar pairs |
|---|---|
| Train | 2019–2020, 2020–2021 |
| Excluded | 2021–2022 |
| Validation | 2022–2023 |
| Excluded | 2023–2024 |
| Test | 2024–2025, 2025–2026 |

Normalization and bank-zone construction use train data only. Train stride is 128, evaluation stride is 256, minimum valid ratio is 0.75, and minimum analysis coverage is 0.05. The historical V3 split has 1,050 / 134 / 268 patches, and the 1,600 balanced training entries are a resampled list, not independent images. There is no calendar-year overlap between splits; spatial overlap across years may remain.

## Data filtering and local raw-data audit

The research report (sections 4.1.2–4.1.4, printed pages 31–37) documents exclusion of the low-quality 2018 composite / 2018–2019 pair, patch screening, and changes to the analysis-mask logic in the expanded pipeline. Section 4.5 distinguishes the historical 268-patch V3 benchmark from the 248-patch Refined comparison. These choices explain why multiple research data versions exist, but the report does not give the two bank-zone pixel counts or establish the precise cause of the remaining canonical discrepancy.

| Contract | Historical V3 | Available original rebuild |
|---|---:|---:|
| Bank-zone pixels | 3,931,686 | 3,845,672 |
| Train | 1,050 | 1,002 |
| Validation | 134 | 124 |
| Test | 268 | 248 |

Using the unchanged original bank-zone functions (30-pixel dilation) and patch acceptance/remap logic, we scanned the 15 supplied raw rasters. The rebuilt bank-zone matches the saved V5 mask **pixel-for-pixel**. Exactly 48 training, 10 validation and 20 test IDs are missing relative to the V3 canonical lists; there are no extra IDs. This matches the 78-ID difference described in the V5 notebook. The original training raster/mask history needed to explain why the historical V3 bank-zone differs is not available. Do not force IDs or adjust thresholds just to reproduce counts.

The available original rebuild also matches the stored Refined split counts, class histograms for all three splits, train valid counts and train mean/std (numeric tolerance 1e-8 relative). This does not prove per-pixel identity of the Refined images; direct refined-raster comparison remains pending. It also means the recorded Refined gain cannot be attributed uniquely to imagery refinement, Copy-Paste or Sentinel-1.

See the [machine-readable audit](../03_DATA_PROTOCOL/dataset_verification/original_raw_verification.json) and observed split lists. The historical benchmark is preserved as recorded, not newly reproduced.

## Access and limitations

Pseudo-labels are derived from MNDWI/Otsu and shoreline processing, not exhaustive independent field truth. The original and refined data can remain on private Kaggle datasets. The three local example pairs in the separate asset package are from the available original rebuild and are not a benchmark; publish only with permission. Confirm the original data version, 2026 acquisition dates, collaborator rights, license terms and any external imagery/annotations before release.
