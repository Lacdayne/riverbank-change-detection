# Running RiverBank AI

## Local checks

The [viewer](../demo/README.md) reads the figures and metrics stored in this repository. The [test suite](verification_status.md) uses local files and synthetic rasters. Both work independently of the Kaggle datasets and model weights.

```bash
python -m pip install -r requirements-tools.txt
python -m unittest discover -s tests -v
python -m pip install -r demo/requirements-ui.txt
streamlit run demo/view_results.py
```

## Evaluating a checkpoint

Inference requires the matching [checkpoint archive](../05_RELEASES/README.md) and input files. The repository includes the manifests and configurations. The datasets and weights are stored separately.

| Task | Notebook |
|---|---|
| Check the annual composites and masks | [Data audit](../06_NOTEBOOK/DATA_AUDIT_AND_PACKAGING.ipynb) |
| Prepare V3 inputs and check the split | [V3 dataset and evaluation](../06_NOTEBOOK/KAGGLE_REPRODUCE_RIVERBANK_V3.ipynb) |
| Inspect three example pairs | [Quick inference](../06_NOTEBOOK/SNUNET_QUICK_INFERENCE.ipynb) |
| Compare two SNUNet-CD checkpoints on Refined | [Refined evaluation](../06_NOTEBOOK/SNUNET_REFINED_VERIFY.ipynb) |
| Evaluate V3 and V5 on identical files | [Paired comparison](../06_NOTEBOOK/SNUNET_V5_FAIR_COMPARISON.ipynb) |
| Inspect predictions and computational cost | [Model analysis](../06_NOTEBOOK/MODEL_COMPARISON_AND_ANALYSIS.ipynb) |

Use a fresh Kaggle GPU session with Internet access and a writable copy of this repository. Attach the relevant raster directories and trusted archives. Set the paths in the selected notebook before running it. The [environment setup](../02_ENVIRONMENT/setup_kaggle_exact.sh) targets Python 3.10, PyTorch 2.1.2 with CUDA 11.8 and Open-CD 1.1.0. The original upstream commit is unknown. Record the revision used for any new run.

## Checking the original V3 split

Set `ANNUAL_DIR` and `LABEL_DIR` to the input directories. Run from the repository root with a new output path.

```bash
bash 02_ENVIRONMENT/setup_kaggle_exact.sh
PY=/kaggle/working/miniforge3/envs/opencd310/bin/python
"$PY" 03_DATA_PROTOCOL/audit_raw_dataset.py \
  --annual-dir "$ANNUAL_DIR" --label-dir "$LABEL_DIR" \
  --manifest 03_DATA_PROTOCOL/manifests/original_2019_2026.json \
  --output /kaggle/working/raw_audit.json
"$PY" 03_DATA_PROTOCOL/prepare_dataset_strict.py \
  --annual-dir "$ANNUAL_DIR" --label-dir "$LABEL_DIR" --python "$PY" \
  --output-root /kaggle/working/RiverBank-V3
```

The [available rasters](dataset.md) produce a different bank mask and 78 fewer patch IDs. The strict build stops at this mismatch and writes `CANONICAL_MISMATCH.json`. For separate qualitative analysis, use a fresh output path with `--allow-variant`. Retain the resulting dataset identity and keep the outputs separate from the benchmark.

If the strict checks pass, set `ASSET_DIR` to the folder containing the original model archives and run the [checkpoint evaluator](../04_RUN/evaluate_saved_models.py).

```bash
"$PY" 04_RUN/evaluate_saved_models.py --experiment v3 --models snunet \
  --data-root /kaggle/working/RiverBank-V3 --archive-dir "$ASSET_DIR" \
  --output /kaggle/working/new_snunet_evaluation
```

Keep the raw audit, `DATASET_IDENTITY.json`, environment versions, archive hashes and `evaluation.json` together. The evaluator records a digest of the test IDs, image pairs and masks.
