# CV entry — suggested English draft

**RiverBank AI — Multispectral Riverbank Change Detection** | Collaborative AI Research Project, 2026

**Tech stack:** Python, PyTorch, Open-CD, Rasterio, Sentinel-2, Google Earth Engine.

- Developed geospatial dataset preparation and QA workflows for paired multispectral Sentinel-2 imagery, with pseudo-label mapping and temporally disjoint evaluation.
- Adapted and benchmarked six Deep Learning architectures using direction-aware augmentation, a hierarchical Focal/Tversky/directional loss, and a directional selection metric.
- Recorded binary change F1 of 79.31% and erosion F1 of 81.83% for SNUNet-CD on the historical 268-patch pseudo-labeled test benchmark; documented reproducibility limits and refined-data/model extensions.

Add **GitHub:** actual public repository URL. Add **Demo:** only if a verified demo exists.

Use the action verbs only for tasks personally performed; adjust after confirming attribution. The 79.31% is a historical reported result, not an independently verified field accuracy or a newly reproduced result. Classical ML is not your personal contribution.

## Interview preparation
- Explain why five multispectral channels are used and why NIR/Red/Green is false color.
- Explain raw four-class labels vs three model classes and why ignore must not be stable.
- Explain how temporal splits and train-only bank-zone reduce leakage; spatial overlap can remain.
- Explain focal, Tversky and directional CE and the selection score; why accuracy alone is misleading.
- Explain V3 vs Refined vs V5, including the documented 78-patch canonical mismatch and why you did not force IDs.
- Explain what remains to be field-validated and why retrospective change detection is not operational early warning.

## LinkedIn draft
I have been working on RiverBank AI, a collaborative research project applying deep learning to multispectral Sentinel-2 riverbank change detection. My focus was data preparation and Deep Learning benchmarking, including direction-aware learning, model evaluation and experimental extensions. The historical V3 benchmark recorded a 79.31% binary change F1 against pseudo-labels. The repository documents the experiment protocols, archived results, data-identity audit and saved-weight verification workflows. [Add actual repository link after publication.]
