# Qualitative and model analysis

The three supported scripts are recovered from the runtime archive and the original model-analysis notebook. Patches are limited to explicit paths, exact best checkpoint names, refusal to overwrite, corrected NIR/Red/Green display (excluding nodata) and reference pseudo-label terminology. The original model math remains unchanged. The old analysis notebook selected 2021 images for 2019 and 2026; its stored predictions and image-dependent analysis must not be represented as valid benchmark evidence.

Run via [analysis notebook](../06_NOTEBOOK/MODEL_COMPARISON_AND_ANALYSIS.ipynb) or `run_analysis.py`. It checks release archive hashes and requires explicit prepared data identity. Use `--allow-variant` for the known available raw-data rebuild; all new output is separate from historical V3. The efficiency script juxtaposes **historical** selection scores with measured compute usage; it does not measure the scores again. Exact recovery and plotting integration still require execution in the recorded Open-CD environment.

`historical/` contains the earlier original tools for source reference only. They are not the supported execution route.
