# Viewing predictions

## Browse saved results

Run these commands from the repository root.

```bash
python -m pip install -r demo/requirements-ui.txt
streamlit run demo/view_results.py
```

The [viewer](view_results.py) displays the V3 benchmark and six [Refined predictions](../results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png) from epoch 84. It reads the saved CSV and figures and requires no weights.

## Run inference

The [quick inference notebook](../06_NOTEBOOK/SNUNET_QUICK_INFERENCE.ipynb) uses the original SNUNet-CD epoch 47 archive and three example pairs prepared from the rebuilt dataset. Both inputs are stored separately. These examples are for visual inspection.

In the [Kaggle environment](../docs/reproducibility.md), set `PY` to the environment's Python executable, `EXAMPLE_ROOT` to the sample directory and `ASSET_DIR` to the archive directory.

```bash
"$PY" demo/inference.py --model snunet --data-root "$EXAMPLE_ROOT" \
  --archive-dir "$ASSET_DIR" --indices 0 1 2 \
  --output /kaggle/working/riverbank_previews
```

Each input pair contains aligned 256 × 256 float32 GeoTIFFs with Green, Red, NIR, SWIR1 and SWIR2 bands. Previews use NIR, Red and Green. Reference masks identify ignored pixels.

The separate [inference app](app.py) expects `DATA_ROOT`, `ARCHIVE_DIR` and `OPENCD_DIR` in the Open-CD environment. Its GPU integration remains unverified.
