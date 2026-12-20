# Data engineering

Two workflows are intentionally separated.

1. **Colab/GEE research acquisition and quality assurance**: source references under `research_reference/` retain the original V3 QA and V4 research code, with private cloud identifiers redacted. The original Colab exports contain IPython shell syntax and manual QGIS/annotation steps, so the `.py.txt` snapshots are not runnable Python modules. The V4 notebook also depends on the original `vrb_infra` package and GEE assets; those were not supplied. Do not execute the reference notebooks against your only copy of Drive data. Some cells include research-only optional stages and work outside the portfolio owner's contribution.
2. **Open-CD data preparation**: the unchanged builder, bank-zone code, class mapping, audit and normalization tools are in `../01_FINAL_SOURCE/tools/`. These are the actual Deep Learning input pipeline, used by the current verification notebooks.

Use [data audit notebook](../06_NOTEBOOK/DATA_AUDIT_AND_PACKAGING.ipynb) or `03_DATA_PROTOCOL/audit_raw_dataset.py` with explicit directories. The original upload notebooks are preserved locally, not published with credentials or private execution outputs. Upload to Kaggle through your account; pin exact dataset versions. See [dataset lineage](../docs/dataset.md).

No attempt was made to refactor the acquisition algorithms or alter model results. Source snapshots are for inspection; a clean end-to-end Colab rerun still requires the GEE project, authorized assets, package dependency and manual workflow.
