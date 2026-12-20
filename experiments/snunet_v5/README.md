# RiverBank SNUNet-Best V5

Original advanced architecture, frozen configs and experiment metadata are preserved under `01_MODEL_AND_CONFIG/`, `03_RESULTS/`, `05_DATA_PROTOCOL/` and `06_ENVIRONMENT/`. Checkpoint epoch 91 is supplied separately in the original release ZIP. The V5 package contains the same six base overlay files as V3 plus `riverbank_snunet_best.py`; the new evaluator adds only this original module when required.

V5 explores spectral feature processing, temporal interaction, global context, dynamic multi-scale fusion, edge-guided learning and deep supervision. It did not exceed the reported historical V3 overall selection score (0.7580 vs 0.7663). The recorded V5 bank-zone and reconstructed patch data differ from historical V3: the notebook forced 78 missing canonical patch IDs. Those historical results are retained, but are not a fully controlled same-data comparison.

The report (Table 4.7, printed page 53) records a 2025–2026 comparison on 134 patch IDs: deposition F1 0.5506 to 0.6105 and selection score 0.7525 to 0.7698, with change and erosion F1 slightly lower. These are historical period-specific scores, not evidence that both raster masks were identical. See the original [comparison CSV](03_RESULTS/SNUNET_BEST_V5_COMPARISON.csv).

Optionally, use [same-test comparison](../../06_NOTEBOOK/SNUNET_V5_FAIR_COMPARISON.ipynb) to evaluate V3 epoch 47 and V5 epoch 91 on the same actual test files, using the frozen per-checkpoint normalization. Do not force IDs. `RESEARCH_TRAINING_REFERENCE.ipynb` is the original research training code with the known numeric-column TypeError corrected; do not rerun it by default. The historical `07_RUN_INSTRUCTIONS` and original environment references are retained as research provenance, not the recommended workflow.
