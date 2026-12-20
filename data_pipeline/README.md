# From satellite imagery to model inputs

## Annual composites and labels

The [Colab references](research_reference/) document image acquisition, quality checks and label preparation. They include exploratory work beyond the six-model benchmark. The exported text files contain notebook commands and manual QGIS steps. Reproducing this stage requires the original Earth Engine assets and, for the V4 workflow, the `vrb_infra` package. Some cells write to Drive.

## Training and evaluation data

The Open-CD workflow starts from annual Sentinel-2 rasters and consecutive-year labels.

1. [Check input files](../03_DATA_PROTOCOL/audit_raw_dataset.py) against the original manifest.
2. [Build the bank mask](../01_FINAL_SOURCE/tools/build_train_only_bank_zone.py) from training years.
3. [Extract aligned five-band patches](../01_FINAL_SOURCE/tools/build_opencd_dataset.py) and map raw labels to stable, erosion and deposition.
4. [Audit the splits](../01_FINAL_SOURCE/tools/audit_opencd_dataset.py) and [compute normalization statistics](../01_FINAL_SOURCE/tools/compute_train_stats.py) from the training data.

The [dataset notes](../docs/dataset.md) explain the 78-patch discrepancy between the original V3 split and the rebuild.
