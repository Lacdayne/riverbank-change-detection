# Refined dataset experiment

Recorded results: baseline V3 epoch 47 and retrained SNUNet epoch 84 were evaluated on the same recorded 248-patch Refined test set. Binary change F1: 0.7726 → 0.7838; erosion F1: 0.7986 → 0.8095; deposition F1: 0.6537 → 0.6647; selection score: 0.7458 → 0.7569. Absolute gain in binary change F1 is 1.12 percentage points. See [raw comparison](comparison_metrics.json).

Original flattened configs, saved logs, manifest, normalization, audit and source notebook are retained. The original qualitative exporter has explicit data path and strict checkpoint loading added. Training reference is not a Run All workflow; its original cells may write to working directories. Use [saved-weight verification](../../06_NOTEBOOK/SNUNET_REFINED_VERIFY.ipynb).

The original raster rebuild audited locally has the same class histograms and aggregate normalization as the recorded Refined dataset. Full Refined raster equality is not established. Changes in training data/sampling and normalization are not isolated; no causal claim that Copy-Paste alone improved the model is justified. The contact sheet in [results](../../results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png) is report Figure 4.10, not a V3 epoch-47 prediction or a new inference result.
