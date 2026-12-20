# RiverBank SNUNet-Best V5

I extended SNUNet-CD with spectral indices, temporal feature interactions, multi-scale fusion, edge guidance and auxiliary supervision. Validation selected epoch 91.

## Test results

| Period | Model | Change F1 | Erosion F1 | Deposition F1 | Selection score |
|---|---|---:|---:|---:|---:|
| 2024–2025 | V5 | 0.6603 | 0.6133 | 0.7078 | 0.6587 |
| 2025–2026 | V5 | 0.8288 | 0.8504 | 0.6105 | 0.7698 |
| 2025–2026 | V3 | 0.8347 | 0.8560 | 0.5506 | 0.7525 |
| Both periods | V5 | 0.7801 | 0.8067 | 0.6765 | 0.7580 |
| Both periods | V3 | 0.7931 | 0.8183 | 0.6743 | 0.7663 |

In 2025–2026, V5 scored 5.99 percentage points higher on deposition F1 across 134 patch IDs. Change and erosion F1 were slightly lower. Across both periods the V5 selection score was lower than the V3 score.

## What limits the comparison?

The original V5 run regenerated 78 missing patch IDs across training, validation and testing. The [bank mask differed from V3](../../docs/dataset.md), so the runs could evaluate different pixels at the same locations. The [comparison notebook](../../06_NOTEBOOK/SNUNET_V5_FAIR_COMPARISON.ipynb) provides a way to test both checkpoints on identical files while retaining each model's normalization.

The original notebook logged the test metrics before a later comparison step failed on string subtraction. The [training reference](RESEARCH_TRAINING_REFERENCE.ipynb) includes a numeric conversion for that step.

[Implementation](01_MODEL_AND_CONFIG/riverbank_opencd/riverbank_snunet_best.py) · [Training configuration](01_MODEL_AND_CONFIG/configs_v3/riverbank_snunet_best_v5.py) · [V5 metrics](metrics.csv) · [V3 period scores](../../results/tables/benchmark_by_period.csv)
