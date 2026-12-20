# Contributions

RiverBank AI was a team research project. My work covered satellite data preparation and the deep learning experiments. A teammate handled the classical machine learning experiments.

| My work | Implementation and results |
|---|---|
| Checked raster alignment, remapped labels and built five-band image pairs with separate training, validation and test years. | [Dataset preparation](../01_FINAL_SOURCE/tools/build_opencd_dataset.py) · [Data audit](dataset.md) |
| Adapted six existing models to predict stable areas, erosion and deposition. Implemented temporal swapping, a three-part loss and a checkpoint selection metric. | [Training components](../01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) · [Configurations](../01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/) |
| Trained and evaluated the models on Kaggle, compared two SNUNet-CD checkpoints on the Refined test set and inspected predicted masks. | [Benchmark](../results/README.md) · [Refined experiment](../experiments/refined_dataset/README.md) |
| Developed and tested a SNUNet variant with spectral indices, temporal feature interactions and multi-scale fusion. | [V5 implementation](../experiments/snunet_v5/01_MODEL_AND_CONFIG/riverbank_opencd/riverbank_snunet_best.py) · [Results](../experiments/snunet_v5/README.md) |

The [model provenance table](../01_FINAL_SOURCE/MODEL_PROVENANCE.csv) identifies the original architectures, upstream implementations and adaptations. See the [bibliography](../01_FINAL_SOURCE/CITATION.bib) and [third-party notices](../01_FINAL_SOURCE/THIRD_PARTY_NOTICES.md).
