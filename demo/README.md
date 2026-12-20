# Optional demo

No demo or Kaggle run is required to view the archived results in this portfolio.

The archived research report already supplies real predictions in Figure 4.10 (Refined epoch 84). The [static viewer](view_results.py) shows those and the saved V3 benchmark; it does not run a model. Install Streamlit and pandas in a separate environment, then `streamlit run demo/view_results.py`.

For **actual inference**, use `06_NOTEBOOK/SNUNET_QUICK_INFERENCE.ipynb`, three approved example pairs and the original SNUNet epoch-47 ZIP. The examples are prepared using the unchanged builder on the available original-data variant, not the historical canonical dataset. They contain A/B and reference masks only, not new predictions. On Kaggle, use the recorded Open-CD environment. The CLI:

```bash
"$PY" demo/inference.py --model snunet --data-root "$EXAMPLE_ROOT" --archive-dir "$ASSET_DIR" --indices 0 1 2 --output /kaggle/working/riverbank_previews
```

Input is five-band float32 256×256 GeoTIFF pairs in Green/Red/NIR/SWIR1/SWIR2 order. The display uses NIR/Red/Green (false color), not RGB; label ignore pixels are excluded from display and evaluation. The example roots are not a benchmark. Do not claim that any newly generated preview is a V3 canonical benchmark result.

After successful CLI inference, the optional Streamlit app can run from the same environment with `DATA_ROOT`, `ARCHIVE_DIR`, and `OPENCD_DIR` set to the approved paths. Install the UI dependency separately or reverify the environment. `streamlit run demo/app.py` is not a deployed or GPU-tested service. Use a screenshot/video from successful inference only after it actually runs.
