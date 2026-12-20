# Learning the direction of riverbank change

Each sample contains two aligned 256 × 256 images with five bands per date. The [six Open-CD configurations](../01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/) predict stable areas, erosion and deposition. FC-EF concatenates the two dates into ten input channels. SNUNet-CD processes the images through a shared encoder.

## Temporal augmentation

A land-to-water transition becomes water-to-land when the dates are reversed. [RandomTemporalSwapPair](../01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) exchanges the two observations with probability 0.5 and swaps the erosion and deposition labels. Stable and ignored pixels keep their labels.

## V3 objective

| Component | Weight | Role |
|---|---:|---|
| Multiclass focal loss | 0.35 | Classify valid pixels into the three classes. |
| Binary Tversky loss | 0.40 | Separate changed pixels from stable areas. |
| Directional cross-entropy | 0.25 | Distinguish erosion from deposition on changed target pixels. |

The [training configuration](../01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/snunet_v3b_precision_balanced.py) specifies the loss coefficients. Invalid pixels are excluded from all three terms.

## Selecting a checkpoint

A prediction of erosion on a deposition pixel counts as a correct binary change and an incorrect direction. To capture both, the [selection metric](../01_FINAL_SOURCE/overlay/riverbank_opencd/v3_extensions.py) averages binary change F1 and the harmonic mean of erosion and deposition F1. A weak score in either direction lowers the harmonic mean.

Validation determines the checkpoint for each model. The selected checkpoint is then evaluated on held-out test years. See the [full protocol](../01_FINAL_SOURCE/RESEARCH_PROTOCOL.md).

## SNUNet V5

The [V5 backbone](../experiments/snunet_v5/01_MODEL_AND_CONFIG/riverbank_opencd/riverbank_snunet_best.py) reconstructs reflectance from normalized bands and computes NDVI, MNDWI, NDMI and NBR. It combines index features with the five bands, compares the two dates at multiple resolutions and fuses decoder features with an edge gate. Auxiliary heads provide supervision during training.

The [V5 results](../experiments/snunet_v5/README.md) include a change in the evaluation mask as well as a change in architecture.
