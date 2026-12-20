# Architecture and learning design

## V3 benchmark

The six established architectures are adapted through the unchanged Open-CD overlay and frozen configs. Inputs are pairs of five-band reflectance patches; the three output classes are stable, erosion and deposition. `01_FINAL_SOURCE/overlay/riverbank_opencd/` registers the custom dataset, loading/transforms, model adaptations and metrics. The six configs in `01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/` are the primary source of actual hyperparameters.

Direction-aware augmentation swaps time A and B and also swaps erosion and deposition labels; stable and ignore remain unchanged. The hierarchical loss combines multiclass focal loss (0.35), binary change Tversky loss (0.40) and directional cross-entropy (0.25) on valid change pixels. The selection metric combines 0.5 × binary change F1 and 0.5 × the harmonic mean of erosion and deposition F1. The direction metric penalizes confusing erosion with deposition even when binary change detection is correct.

## Experimental V5

See the original implementation in `experiments/snunet_v5/01_MODEL_AND_CONFIG/riverbank_opencd/riverbank_snunet_best.py`.

```mermaid
flowchart TD
  A[Five-band A and B] --> B[Spectral feature stems]
  B --> C[Multilevel temporal feature interaction]
  C --> D[Context and dynamic scale fusion]
  D --> E[Directional segmentation heads]
  E --> F[Three-class prediction]
  E --> G[Auxiliary and edge-guided learning during training]
```

The diagram is conceptual; the source and saved configs are authoritative for tensor dimensions, module ordering and exact hyperparameters. V5 is an experimental extension, not a proven overall improvement on the historical benchmark.
