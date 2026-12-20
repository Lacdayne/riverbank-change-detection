# Model analysis

The [analysis notebook](../06_NOTEBOOK/MODEL_COMPARISON_AND_ANALYSIS.ipynb) and [runner](run_analysis.py) select input rasters by exact year and check the model archives. The scripts under `historical/` preserve the earlier workflow.

An earlier run selected the 2021 image for both 2019 and 2026. Its predictions and image-dependent diagnostics are excluded from the reported evidence. The corrected workflow still needs a GPU run with verified inputs.

| Script | Output |
|---|---|
| [Export predictions](export_all_models_sequential.py) | Masks and false-color previews for six models |
| [Inspect SNUNet-CD](analyze_snunet_publication.py) | Directional errors and sensitivity analyses |
| [Compare computational cost](analyze_all_models_efficiency.py) | Runtime and memory measurements alongside existing benchmark scores |

The efficiency analysis reads the saved selection scores. It measures computational cost separately. See [dataset identity](../docs/dataset.md) before interpreting a new run.
