# RiverBank AI — Multispectral Riverbank Change Detection

Deep-learning benchmark for detecting riverbank erosion and deposition from paired Sentinel-2 satellite observations. Six established change-detection architectures are adapted to five-band multispectral inputs and a three-class directional task.

**Research portfolio · Python 3.10 · PyTorch 2.1.2 · Open-CD 1.1.0 · Rasterio · CUDA 11.8**

| Models evaluated | Held-out test patches | Best binary change F1 | Best selection score |
|---:|---:|---:|---:|
| 6 | 268 | 0.7931 | 0.7663 |

These are **recorded V3 results against pseudo-labels**, not independently verified field accuracy. SNUNet-CD is the highest-scoring model in this benchmark, not a claim of state-of-the-art performance. The original research metrics, model implementations, training configurations and checkpoints are preserved. All figures and results shown here are recorded research evidence; this portfolio can be reviewed without a GPU, dataset download or live inference.

## What this project demonstrates

- Geospatial dataset engineering: paired GeoTIFF loading, five-band reflectance scaling, train-only bank-zone generation and patch extraction.
- Temporal evaluation: non-overlapping calendar years across training, validation and test splits; strict canonical patch verification.
- Deep learning adaptation: six Open-CD architectures with five channels per observation and three output classes.
- Direction-aware training: temporal reversal also swaps erosion/deposition labels; hierarchical focal, Tversky and directional cross-entropy loss.
- Evaluation and research engineering: saved configs, recorded environment, validation-based checkpoint selection, registry, log-derived plots and checksummed release assets.

This is a collaborative academic project. The portfolio focuses on data preparation/QA and the Deep Learning experiments; Classical ML is not claimed as the portfolio owner’s contribution. See [contributions and attribution](docs/contributions.md).

## Recorded qualitative prediction examples

![SNUNet Refined qualitative predictions](results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png)

*Research report Figure 4.10: six representative examples from SNUNet Refined (epoch 84). The columns show the two NIR/Red/Green false-color observations, reference pseudo-label and saved model prediction. This is a recorded Refined result, not a V3 prediction or live inference.*

## Workflow

```mermaid
flowchart TD
  A[Annual Sentinel-2 composites and pseudo-labels] --> B[Five-band inputs and train-only bank-zone]
  B --> C[256 x 256 patches and temporal splits]
  C --> D[Six adapted Open-CD architectures]
  D --> E[Hierarchical loss and validation checkpoint selection]
  E --> F[Held-out three-class predictions]
  F --> G[Class-specific F1 and binary change F1]
```

The model receives Green, Red, NIR, SWIR1 and SWIR2 bands at each observation. Stable land/water are merged into class 0, erosion is class 1, deposition is class 2; missing observations and pixels outside the analysis mask use ignore label 255.

## Recorded benchmark

![Selection score ranking](results/figures/01_score_selection_ranking.png)

| Model | Best epoch | Change F1 | Erosion F1 | Deposition F1 | Selection score |
|---|---:|---:|---:|---:|---:|
| **SNUNet-CD** | 47 | **0.7931** | **0.8183** | **0.6743** | **0.7663** |
| ChangeFormer MIT-B0 | 71 | 0.6703 | 0.7012 | 0.5119 | 0.6311 |
| TinyCD-MS3 | 75 | 0.6655 | 0.7108 | 0.4888 | 0.6224 |
| BIT | 59 | 0.6379 | 0.6781 | 0.4619 | 0.5937 |
| FC-EF | 49 | 0.5290 | 0.5389 | 0.4928 | 0.5219 |
| FC-Siam-Diff | 77 | 0.6960 | 0.5425 | 0.1756 | 0.4807 |

The custom selection score equally weights binary change F1 and the harmonic mean of erosion/deposition F1. FC-Siam-Diff illustrates why detection alone is insufficient: its directional deposition F1 is low even though its binary change F1 is 0.6960.

![Validation curves](results/figures/06_validation_curves.png)

All six recorded training logs confirm the validation-selected best epochs. The supplied test logs of five models match the registry to rounding precision; the BIT test log was not included in the original release. See [log cross-check](results/log_crosscheck.json), [overall metrics](results/tables/benchmark_overall.csv), [period metrics](results/tables/benchmark_by_period.csv) and [result provenance](results/README.md). The recorded experiments use one seed (42).

## Recorded experimental extensions

### Data refinement — SNUNet-CD (Refined)

The original checkpoint and the retrained model were evaluated on the same recorded 248-patch Refined test set (report Table 4.6).

| Metric | Original checkpoint | Refined training |
|---|---:|---:|
| Change F1 | 0.7726 | 0.7838 |
| Erosion F1 | 0.7986 | 0.8095 |
| Deposition F1 | 0.6537 | 0.6647 |
| Selection score | 0.7458 | 0.7569 |

![Original versus refined experiment](results/refined/Figure_4_8_snunet_original_refined_comparison.png)

The historical 268-patch V3 benchmark is shown in the figure only as a reference. The recorded gain in change F1 is 1.12 percentage points on the 248-patch test set. Changes in the training workflow are not isolated; no causal claim is made for Copy-Paste or Sentinel-1 alone. See [Refined experiment](experiments/refined_dataset/README.md).

### Architecture extension — RiverBank SNUNet-Best V5

The advanced model adds spectral indices, directional temporal interaction, multi-scale context, dynamic fusion, edge guidance and deep supervision.

| Reported 2025–2026 result (134 patch IDs) | V3 baseline | V5 |
|---|---:|---:|
| Change F1 | 0.8347 | 0.8288 |
| Erosion F1 | 0.8560 | 0.8504 |
| Deposition F1 | 0.5506 | 0.6105 |
| Selection score | 0.7525 | 0.7698 |

The recorded period-specific comparison (report Table 4.7) shows a 5.99-point gain in deposition F1 and a 1.73-point gain in selection score, alongside slightly lower change and erosion F1. The recorded V5 overall selection score is 0.7580, below the historical V3 value of 0.7663. The rebuilt masks differ, so matching patch IDs alone do not establish an identical evaluation dataset. These values are retained as historical results, not a newly verified controlled comparison. See [V5 experiment](experiments/snunet_v5/README.md) and [architecture notes](docs/architecture.md).

## Data and evaluation protocol

The low-quality 2018 composite and 2018–2019 labels were excluded from the Original upload. The three experiments retain their own historical evaluation protocols. The available raw upload matches its manifest, but the derived V3 historical bank-zone and patch contract are not reproduced exactly; the precise cause of that remaining discrepancy has not been established. The [dataset audit](docs/dataset.md) documents the evidence in detail. No recorded metrics, model weights or thresholds were changed.

## Explore the project

**No setup is necessary to review this portfolio.** Start with the prediction figures and benchmark above, then browse:

- [Model architecture and loss](docs/architecture.md)
- [V3 source and configs](01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/)
- [Recorded results and provenance](results/README.md)
- [Refined and V5 experiment source](experiments/README.md)
- [Data engineering and QA](data_pipeline/README.md)

For an optional local viewer of saved results:

```bash
python -m pip install -r demo/requirements-ui.txt
streamlit run demo/view_results.py
```

This viewer displays archived results, not live model inference. The original checkpoint workflows and six optional notebooks are included for further investigation; see [running the research code](docs/reproducibility.md) and [model assets](05_RELEASES/README.md). No new GPU inference or end-to-end reproduction is claimed, and neither is a prerequisite to reading this research portfolio.

The lightweight local test suite can be run independently of Open-CD and model weights:

```bash
python -m pip install -r requirements-tools.txt
python -m unittest discover -s tests -v
```

The tests include synthetic integration and original-class math checks with registry stand-ins. They do not substitute for Open-CD/GPU integration testing. See [verification status](docs/verification_status.md).

## Repository layout

| Directory | Purpose |
|---|---|
| `01_FINAL_SOURCE/` | Custom Open-CD overlay, six frozen configs, source provenance and tools |
| `02_ENVIRONMENT/` | Recorded versions and environment setup |
| `03_DATA_PROTOCOL/` | Dataset construction, canonical IDs and normalization statistics |
| `04_RUN/` | Asset verification, smoke test, training and checkpoint evaluation |
| `05_RELEASES/` | External asset instructions and SHA-256 manifest |
| `06_NOTEBOOK/` | Six explicit audit, verification, analysis and quick inference notebooks |
| `results/` | Recorded metrics, archived real figures and provenance |
| `demo/` | Inference preview and optional Streamlit UI |
| `experiments/` | Original V5 and Refined configs, source, results, and training references |
| `analysis/` | Recovered and path-corrected analysis/visualization tools |
| `data_pipeline/` | Colab/GEE research source references; actual DL builder is under `01_FINAL_SOURCE/` |
| `docs/` | Dataset, reproduction, limitations, release preparation |

## Limitations and future work

- Pseudo-label agreement is not independent ground truth or validated physical erosion accuracy.
- The split controls annual overlap, not spatial independence; external region validation and multiple seeds are needed.
- V5 and refined-dataset results use different evaluation protocols; they are not part of the V3 ranking. See [experimental notes](experiments/README.md).
- Retrospective change detection does not forecast future erosion or constitute an operational early-warning system.
- The 2026 acquisition window, dataset rights, raw-data access and independent field reference require confirmation. See [limitations](docs/limitations.md).

## Attribution and responsible sharing

This work adapts established architectures from [Open-CD](https://github.com/likyoo/open-cd), not six novel architectures. See [model provenance](01_FINAL_SOURCE/MODEL_PROVENANCE.csv), [citations](01_FINAL_SOURCE/CITATION.bib) and [third-party notices](01_FINAL_SOURCE/THIRD_PARTY_NOTICES.md).

This was a collaborative research project. The portfolio focuses on the owner’s data engineering and Deep Learning work; classical ML is excluded from the owner’s claimed contribution. The repository owner has confirmed the rights and approvals required for this public release, including collaborator/institutional approval, dataset and weight permissions, and applicable licenses. See [contributions](docs/contributions.md) and [publication checklist](docs/publication_checklist.md). No project-wide license has been assigned without authorization.
