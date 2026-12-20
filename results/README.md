# Results by test period

All six models scored higher on binary change F1 in 2025–2026 than in 2024–2025. **Every model also scored lower on deposition F1.**

| Model | Change F1, 2024–25 | Change F1, 2025–26 | Deposition F1, 2024–25 | Deposition F1, 2025–26 |
|---|---:|---:|---:|---:|
| SNUNet-CD | 0.6783 | 0.8347 | 0.7287 | 0.5506 |
| FC-Siam-Diff | 0.5501 | 0.7482 | 0.3222 | 0.0777 |
| ChangeFormer MIT-B0 | 0.5046 | 0.7235 | 0.5704 | 0.3833 |
| TinyCD-MS3 | 0.4860 | 0.7368 | 0.5660 | 0.3207 |
| BIT | 0.4484 | 0.7023 | 0.5051 | 0.3637 |
| FC-EF | 0.4444 | 0.5610 | 0.5530 | 0.3752 |

For SNUNet-CD, change F1 rose by 15.64 percentage points while deposition F1 fell by 17.81 points. Two test periods and one training seed per model are insufficient to establish a trend or explain the difference.

The [overall scores](tables/benchmark_overall.csv) pool valid pixels across both periods. Averaging the two [period scores](tables/benchmark_by_period.csv) would give a different result. The [metric implementation](../01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) counts both erosion and deposition as change.

## Figures and logs

- [Class-specific F1](figures/03_classwise_f1.png) and [precision and recall](figures/04_precision_recall_tradeoff.png) describe the 268-patch V3 benchmark.
- [Validation curves](figures/06_validation_curves.png) use [100 epochs per model](tables/validation_curves.csv). The [log comparison](log_crosscheck.json) covers all six validation runs and five test logs. BIT's original test log is missing.
- [Figure 4.10](refined/Figure_4_10_snunet_refined_qualitative_predictions.png) shows six predictions from the Refined checkpoint at epoch 84. [Figure 4.8](refined/Figure_4_8_snunet_original_refined_comparison.png) compares the checkpoints on the Refined split.
- The [figure index](figure_provenance.csv) lists the sources. The [analysis notes](../analysis/README.md) explain why a separate run with mismatched image years was excluded.
