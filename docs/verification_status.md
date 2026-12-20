# Experiment records and reproducibility

## Kaggle experiments

| Experiment | Evidence | Scope |
|---|---|---|
| V3 benchmark | [Training history](../results/tables/validation_curves.csv) and [test scores](../results/tables/benchmark_overall.csv) | Six models, 100 epochs each, one seed. Validation selected the checkpoints. Five test logs agree with the registry to rounding precision. BIT's test log is unavailable. |
| SNUNet-CD Refined | [Checkpoint metrics](../experiments/refined_dataset/comparison_metrics.json) and [predictions](../results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png) | The original and retrained checkpoints were tested on the same 248 patches. The epoch 84 inference run processed all 248 patches. |
| SNUNet V5 | [Test metrics](../experiments/snunet_v5/metrics.csv) and [training reference](../experiments/snunet_v5/RESEARCH_TRAINING_REFERENCE.ipynb) | After 100 epochs, the epoch 91 checkpoint was evaluated on 268 patches overall, including 134 for 2025–2026. Rebuilding 78 patch IDs across the three splits affected comparability with V3. |

The Kaggle runs included smoke tests, checkpoint loading and inference. The notebooks in this repository omit cell outputs. The tables and figures above come from the original experiments.

A separate six-model analysis run used a 2021 image for both 2019 and 2026. Its image-dependent results are excluded. See [analysis notes](../analysis/README.md).

## What can be checked locally

The [tests](../tests/) cover label mapping, calendar splits, synthetic GeoTIFF preparation, model metadata and metric calculations. Three tests use PyTorch and skip when it is unavailable. They exercise class logic with minimal replacements for the OpenMMLab registry.

```bash
python -m pip install -r requirements-tools.txt
python -m unittest discover -s tests -v
```

The [original packaging check](local_validation.json) records 20 passing tests. Its GPU and publication fields describe that local check only. [GitHub Actions](https://github.com/Lacdayne/riverbank-change-detection/actions) runs the lightweight suite separately.

## Reproducing the results

All 15 original rasters matched their upload manifest. The [rebuild](dataset.md) produced a different bank mask and 248 test patches, compared with 268 in V3. Exact V3 reconstruction and a file-by-file comparison of the Refined rasters remain open.

The [source manifest](frozen_source_sha256.json) covers 44 model, configuration and data preparation files. The [asset manifest](../05_RELEASES/all_assets_sha256.json) lists eight external archives. A fresh [GPU evaluation](reproducibility.md) requires the corresponding data and weights.
