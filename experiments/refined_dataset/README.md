# SNUNet-CD on the Refined test set

I tested the original SNUNet-CD checkpoint and a retrained model on the same 248 patches. Binary change F1 increased by **1.12 percentage points**. Both directional F1 scores also improved.

| Checkpoint | Change F1 | Erosion F1 | Deposition F1 | Selection score |
|---|---:|---:|---:|---:|
| Original, epoch 47 | 0.7726 | 0.7986 | 0.6537 | 0.7458 |
| Retrained, epoch 84 | 0.7838 | 0.8095 | 0.6647 | 0.7569 |

The original checkpoint scored 0.7931 on the 268-patch V3 benchmark. The relevant baseline here is 0.7726 because the test set changed. Differences in training data, sampling and normalization prevent attribution to any single intervention.

[Metrics](metrics.csv) · [Checkpoint comparison](comparison_metrics.json) · [Prediction examples](../../results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png) · [Evaluation notebook](../../06_NOTEBOOK/SNUNET_REFINED_VERIFY.ipynb)

The [training notebook](RESEARCH_TRAINING_REFERENCE.ipynb) preserves the research workflow. Some cells write to the working directory. Use the evaluation notebook to test existing checkpoints.
