# RiverBank AI | Test results and error analysis

[Project overview](../README.md) · [Test scores](tables/benchmark_overall.csv) · [Scores by period](tables/benchmark_by_period.csv) · [Validation history](tables/validation_curves.csv)

## How the ranking changes with the metric

![Six-model heatmap of erosion, deposition, change, directional harmonic mean and combined score](v3/Figure_4_6_deep_learning_metric_heatmap.png)

SNUNet-CD led on all three F1 measures. **Second place depends on the question.** FC-Siam-Diff detected change with 69.60% F1, ahead of ChangeFormer MIT-B0 at 67.03%. On deposition, their order reversed (17.56% vs. 51.19%).

The [combined score](../docs/architecture.md) averages change F1 and the harmonic mean of erosion and deposition F1. A low directional score brings the harmonic mean down. ChangeFormer ranked second by this measure (0.6311), while FC-Siam-Diff ranked sixth (0.4807).

## Precision and recall

![One point per model, with change recall on the horizontal axis and change precision on the vertical axis](figures/04_precision_recall_tradeoff.png)

FC-Siam-Diff had the highest precision (80.16%). SNUNet-CD gave up **2.57 percentage points of precision** and gained **19.62 points of recall** (81.12% vs. 61.50%). Each point represents a saved checkpoint at its recorded operating point.

## Results by test period

| Model | Change F1, 2024–25 | Change F1, 2025–26 | Deposition F1, 2024–25 | Deposition F1, 2025–26 |
|---|---:|---:|---:|---:|
| SNUNet-CD | 67.83% | 83.47% | 72.87% | 55.06% |
| FC-Siam-Diff | 55.01% | 74.82% | 32.22% | 7.77% |
| ChangeFormer MIT-B0 | 50.46% | 72.35% | 57.04% | 38.33% |
| TinyCD-MS3 | 48.60% | 73.68% | 56.60% | 32.07% |
| BIT | 44.84% | 70.23% | 50.51% | 36.37% |
| FC-EF | 44.44% | 56.10% | 55.30% | 37.52% |

![SNUNet-CD test metrics for 2024–2025 and 2025–2026. Erosion F1 rises as deposition F1 falls.](v3/recovered/09_snunet_period_analysis.png)

For SNUNet-CD, erosion F1 rose from **62.26% to 85.60%**. Deposition F1 fell from **72.87% to 55.06%**. The harmonic mean of those two scores barely moved (0.6715 to 0.6702). A single summary score hides which class became harder.

All six models improved on binary change F1 and declined on deposition F1. With two periods and one training seed per model, we cannot establish a long-term trend. The [overall F1 scores](tables/benchmark_overall.csv) pool valid pixels across the two periods. A simple average of the period scores gives a different result.

## Checkpoint selection

![SNUNet-CD validation metrics over the original 100 training epochs](v3/Figure_4_7_snunet_v3_validation.png)

The original SNUNet-CD validation score peaked at **epoch 47** (0.6873). Deposition F1 remained below erosion F1 through much of training. I used validation performance to select each checkpoint before evaluating the held-out years.

![Refined SNUNet-CD validation history with the selected checkpoint at epoch 84](refined/Figure_4_9_snunet_refined_validation.png)

The [Refined run](../experiments/refined_dataset/README.md) selected **epoch 84**. Testing the original and retrained checkpoints on the same 248 pairs gave the following results.

| Checkpoint | Change F1 | Erosion F1 | Deposition F1 |
|---|---:|---:|---:|
| Original, epoch 47 | 77.26% | 79.86% | 65.37% |
| Retrained, epoch 84 | 78.38% | 80.95% | 66.47% |
| Difference in percentage points | +1.12 | +1.09 | +1.10 |

The [six example predictions](refined/Figure_4_10_snunet_refined_qualitative_predictions.png) are from the retrained checkpoint. In row 3, the model captures the large erosion patch at lower left. Row 4 shows errors on small, scattered deposition patches. These examples illustrate individual cases. The table uses all 248 test pairs.

## Did V5 improve deposition?

| Evaluation | Change F1 | Erosion F1 | Deposition F1 | Combined score |
|---|---:|---:|---:|---:|
| V3, 2025–2026 | 83.47% | 85.60% | 55.06% | 0.7525 |
| V5, 2025–2026 | 82.88% | 85.04% | 61.05% | 0.7698 |
| V3, both periods | 79.31% | 81.83% | 67.43% | 0.7663 |
| V5, both periods | 78.01% | 80.67% | 67.65% | 0.7580 |

The [V5 run](../experiments/snunet_v5/metrics.csv) had a 5.99-point deposition F1 advantage in 2025–2026. Across both periods the gap narrowed to **0.22 points**, and V3 had the higher combined score.

The [data audit](../docs/dataset.md) found different riverbank masks and 78 regenerated patch IDs across all splits. Testing both checkpoints on [identical rasters and valid pixels](../06_NOTEBOOK/SNUNET_V5_FAIR_COMPARISON.ipynb) would help isolate the architecture’s contribution.

## Evidence and limits

- The [test labels](../docs/dataset.md) come from satellite water masks. Water levels and mixed shoreline pixels can affect the apparent position of a bank.
- The [log check](log_crosscheck.json) covers six complete validation histories and five matching test logs. BIT’s original test log is missing.
- The new [F1 comparison](figures/v3_test_f1.svg) and [period differences](figures/v3_period_deltas.svg) use the two test CSVs above. Differences subtract 2024–2025 F1 from 2025–2026 F1, in percentage points.
- The [figure index](figure_provenance.csv) records the original plots. The [analysis notes](../analysis/README.md) document the separate run excluded for mismatched image years.
