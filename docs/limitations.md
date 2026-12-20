# Limitations and responsible use

- Label quality: water-boundary pseudo-labels may encode seasonal water levels, registration error, clouds, mixed pixels and label-generation biases. The reported F1 scores are not field-verified accuracy.
- Generalization: temporal holdout reduces annual overlap but does not establish spatial independence or cross-region robustness. A spatial holdout and independent reference annotations are needed.
- Experiment design: the archived benchmark uses one seed (42), different batch sizes for different architectures and a shared epoch budget, not equal compute. Report multiple seeds and efficiency metrics in later studies.
- Scope: detection between two observed dates is retrospective. Reach-level aggregation and 1–3 year forecasting require a separate future-target dataset, temporal cutoff and prospective evaluation. This project is not an operational warning tool.
- V5 and refined data: do not combine metrics from different masks or test protocols in a single ranking. See [experiments](../experiments/README.md).
- Publication: actual input data, release rights, individual contributions and external access still need owner confirmation. The demo code requires GPU/environment validation before deployment.

- Data identity: the available original raw files match their upload manifest but not the canonical historical V3 derived contract. See [dataset audit](dataset.md). Full Refined raster equality and new GPU evaluation are pending.
