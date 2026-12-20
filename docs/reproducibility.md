# Optional: reproduce or verify the research

These instructions are for anyone who wishes to run the code. They are not required for viewing the portfolio or citing its recorded research results. No new GPU run is claimed.

## Choose the objective

- **Qualitative demonstration**: use `06_NOTEBOOK/SNUNET_QUICK_INFERENCE.ipynb` and the three approved example pairs (no complete dataset needed).
- **New evaluation on the available original data**: use `06_NOTEBOOK/KAGGLE_REPRODUCE_RIVERBANK_V3.ipynb`. It verifies raw hashes and builds a separate variant; it never replaces the recorded scores.
- **Historical canonical V3 reproduction**: requires the original canonical raster/mask provenance and a strict build that matches the recorded bank-zone, IDs, class histograms and train statistics. The supplied original inputs fail that contract. Do not bypass this by forcing IDs.
- **Refined/V5 evaluation**: use the corresponding notebooks. V3/V5 comparison hashes the same test raster set for both models; Refined compares two checkpoints on the same refined test set.

## Kaggle steps

1. Create a fresh private Kaggle notebook with T4 GPU and Internet enabled. Attach the extracted source package and original model assets as private datasets (or use a writable source checkout).
2. Attach the authorized Original/Refined Kaggle version. Edit only the exact `SOURCE_INPUT`, `ASSET_DIR` and dataset path settings in the notebook. Keep the names and files inside ZIPs unchanged.
3. Run the setup. It installs the recorded Python 3.10/PyTorch 2.1.2+cu118/Open-CD v1.1.0 environment and saves the actual upstream Git commit. No original commit hash is available. Use a fresh work directory/session rather than deleting an existing environment.
4. Run the raw-data audit and build. For an exact historical dataset, omit `--allow-variant`; do not change source masks or thresholds. For the known current data use the explicit variant option and retain `DATASET_IDENTITY.json`.
5. Run the saved-weight evaluation and/or quick inference, then download outputs, logs and data identity. Each run writes a new directory and refuses an existing output.

## CLI for the available original dataset

```bash
# Run in a writable source checkout on Kaggle; set exact paths first.
bash 02_ENVIRONMENT/setup_kaggle_exact.sh
PY=/kaggle/working/miniforge3/envs/opencd310/bin/python
"$PY" 03_DATA_PROTOCOL/audit_raw_dataset.py --annual-dir "$ANNUAL_DIR" --label-dir "$LABEL_DIR" --manifest 03_DATA_PROTOCOL/manifests/original_2019_2026.json --output /kaggle/working/raw_audit.json
"$PY" 03_DATA_PROTOCOL/prepare_dataset_strict.py --annual-dir "$ANNUAL_DIR" --label-dir "$LABEL_DIR" --python "$PY" --output-root /kaggle/working/RiverBank-Original-Verified --allow-variant
"$PY" 04_RUN/evaluate_saved_models.py --experiment v3 --models snunet --data-root /kaggle/working/RiverBank-Original-Verified --archive-dir "$ASSET_DIR" --output /kaggle/working/new_snunet_evaluation
```

Set `ANNUAL_DIR`, `LABEL_DIR`, `ASSET_DIR` before use. For a genuinely matching canonical dataset, run `04_RUN/test_official_checkpoints.py --data-root <canonical-root> --archive-dir <original-ZIP-directory>` after strict verification. Its outputs compare to the historical registry. Do not run `train_all.sh` merely to show the portfolio.

## Evidence to keep

Record raw audit hashes, prepared dataset identity, environment lock, resolved Git commit, checkpoint hashes, test dataset digest, test logs and PNG outputs. Do not copy numerical results from a different dataset into historical V3. Neither the GPU workflow nor Streamlit deployment was executed in this packaging environment.
