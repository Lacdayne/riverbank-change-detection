# Interpreting the results

**What do the labels measure?** A land-to-water transition is labeled as erosion and a water-to-land transition as deposition. Seasonal water levels, cloud contamination, image registration and mixed pixels can affect the inferred boundary. Independent field observations would be needed to quantify physical bank movement.

**Where might performance differ?** The year split tests later observations of the same region. A geographic holdout would test transfer to other river reaches. The acquisition window for the 2026 composite also needs to be documented before treating it as a full calendar year.

**How stable is the ranking?** Each V3 model trained for 100 epochs with seed 42. Batch sizes differed, so the number of optimizer steps varied. The results describe those runs. Repeated seeds would help estimate training variability.

**Which comparisons are valid?** Both Refined checkpoints used the same 248 test patches. The original V3 and V5 bank masks differed. A controlled comparison needs both checkpoints evaluated on the same rasters, masks and valid pixels. See the [data audit](dataset.md).

**Can this predict future erosion?** The model requires observations from both dates. Forecasting would require a prediction date, a future target and evaluation using only inputs available by that date.
