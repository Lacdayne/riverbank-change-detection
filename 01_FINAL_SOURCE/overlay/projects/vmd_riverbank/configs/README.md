# RiverBank V3 — Frozen benchmark configurations

The `v3/` directory contains the six final configurations used for the recorded
100-epoch V3 benchmark. These files are retained for reproducibility and should
not be regenerated using the legacy `tools/render_configs.py` workflow.

| Configuration | Model | Train batch size |
|---|---|---:|
| `bit_v3b_precision_balanced.py` | BIT | 8 |
| `changeformer_mit_b0_v3b_precision_balanced.py` | ChangeFormer MIT-B0 | 4 |
| `fc_ef_v3b_precision_balanced.py` | FC-EF | 8 |
| `fc_siam_diff_v3b_precision_balanced.py` | FC-Siam-Diff | 8 |
| `snunet_v3b_precision_balanced.py` | SNUNet-CD | 4 |
| `tinycd_ms3_v3b_precision_balanced.py` | TinyCD-MS3 | 8 |

All configurations use five bands per observation (Green, Red, NIR, SWIR1,
SWIR2), three classes (stable, erosion, deposition), ignore label 255, 256 × 256
patches, `splits/train_v3_balanced.txt`, training-only mean/std, temporal swap
augmentation, the hierarchical loss, seed 42 and validation checkpoint
selection using `rb/Score_selection`. FC-EF concatenates both observations into
10 channels. Pretrained RGB weights are disabled.

The original configs target the Kaggle dataset path
`/kaggle/working/VMD-RiverBank-OpenCD-V3`. The custom components under
`overlay/riverbank_opencd/` must be installed into the Open-CD environment.

## Run the frozen configs

Run the following from the root of the RiverBank bundle, not this directory.
Use a Kaggle Linux notebook with a compatible GPU and the canonical input data.

```bash
bash 02_ENVIRONMENT/setup_kaggle_exact.sh
/kaggle/working/miniforge3/envs/opencd310/bin/python 03_DATA_PROTOCOL/prepare_dataset_strict.py
/kaggle/working/miniforge3/envs/opencd310/bin/python 03_DATA_PROTOCOL/verify_canonical_dataset.py
bash 04_RUN/smoke_test.sh
bash 04_RUN/train_all.sh snunet
```

To evaluate the saved SNUNet checkpoint rather than train from scratch, first
put `SNUNET_V3B_FULL100_RELEASE.zip` in `05_RELEASES/`, then run:

```bash
/kaggle/working/miniforge3/envs/opencd310/bin/python 04_RUN/test_official_checkpoints.py --models snunet --periods overall 2024_2025 2025_2026
```

Run `bash 04_RUN/train_all.sh` without model arguments to train all six models.
See the bundle's `README_FIRST_VI.md`, `01_FINAL_SOURCE/RESEARCH_PROTOCOL.md`
and `03_DATA_PROTOCOL/EXPECTED_DATASET_PROTOCOL.json` for details.

## Modifying configurations

Do not overwrite the frozen V3 files or edit the canonical normalization
statistics to match a new dataset. Use a separate config and experiment name
for different data paths, normalization, seeds, hyperparameters or model
architectures. Keep resulting metrics separate from the V3 benchmark unless
the evaluation protocol is confirmed to be identical.
