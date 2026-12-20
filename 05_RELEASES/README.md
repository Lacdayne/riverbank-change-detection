# Checkpoint archives

Weights are stored separately. The [archive manifest](all_assets_sha256.json) records filenames, sizes, SHA-256 hashes and checkpoint paths for the six V3 models, SNUNet-CD Refined (epoch 84) and SNUNet V5 (epoch 91).

The [V3 metadata](checksums.json) maps each model to its original archive. Pass the folder containing the unchanged ZIP files to the [evaluator](../04_RUN/evaluate_saved_models.py) with `--archive-dir`. It checks each archive before extraction. Use only trusted checkpoints.

See [running the experiments](../docs/reproducibility.md) for the required inputs and environment.
