# Verification status — research portfolio

## Actually executed locally

- 15/15 original annual/pseudo-label GeoTIFFs matched the original SHA-256 and size manifest; raw audit script also executed successfully against the actual inputs.
- 44 protected files checked byte-for-byte against the source archives (V3 core model overlay and configs, registry, builder/QA/stats, split contract and statistics, V5 original model/config source, Refined configs).
- Rebuilt the train-only bank-zone in memory using the original functions: 3,845,672 pixels, pixel-identical to the saved V5 mask.
- Scanned original raw raster windows with the original patch acceptance and label remap logic. Observed 1,002/124/248 patches; 78 canonical IDs absent (48/10/20), no extra IDs.
- Recomputed the train statistics using original float32 scaling and pooled valid A/B pixels. Observed class histograms and mean/std match the recorded Refined aggregates; no direct refined raster equality is claimed.
- Prepared three actual held-out five-band GeoTIFF examples, reference masks, and provenance. No predictions were generated here.
- Eight original release archives inspected with ZIP CRC checks; individual SHA-256 recorded. Six V3 releases match the existing original asset manifest. No model weights were changed.
- Restored genuine figures from the report/recovery assets and recorded Refined notebook image outputs; source provenance documented.
- 20/20 lightweight tests passed locally on Python 3.13 and CPU PyTorch. The test suite includes synthetic pipeline integration and math tests from original class bodies with minimal registry stand-ins. This does not verify Open-CD runtime integration.
- Stored V3 tables/log cross-checks pass the package contract tests (600 validation entries, five model test logs; BIT held-out log unavailable in the supplied original release).

## Not completed or not established

- The actual canonical V3 dataset is still not reproduced. The current original data are verified against their upload manifest, not the historical V3 derived data contract. No mask/threshold/patch ID was altered to hide this.
- The full Refined rasters and original `vrb_infra` dependency were not available. Refined file hash matching and GEE/Colab end-to-end execution remain pending.
- Local runtime has CPU PyTorch but no recorded Open-CD/MMEngine/CUDA stack. No checkpoint was deserialized or executed; no fresh real model predictions, same-test comparison, GPU benchmark or Streamlit deployment has been tested. New GPU workflows are implementation candidates for verification.
- The earlier analysis notebook's saved image-dependent outputs were excluded from valid public evidence because 2019/2026 selected 2021 imagery. Corrected analysis source still needs a fresh run.
- No remote GitHub, Kaggle publication, Hugging Face model or CI run was performed. The dataset versions, attribution, collaboration rights, licenses and permissions must be confirmed by the owner.
- The original report contains personal information; it is not included in the public source package. Historical code snapshots may require further owner review before publication.

This is the final packaged research portfolio for reviewing recorded academic work. New GPU inference, exact historical reproduction and deployment are optional follow-up investigations, not publication requirements for a clearly labelled research portfolio. Owner approval and permission for public sharing remain necessary.
