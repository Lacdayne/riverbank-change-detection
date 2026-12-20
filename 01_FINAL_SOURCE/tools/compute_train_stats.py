#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute train-only multispectral normalization statistics and class weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

IGNORE = 255


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root")
    parser.add_argument("--split-file", default="splits/train.txt")
    parser.add_argument("--output", default="dataset_stats.json")
    parser.add_argument("--max-weight", type=float, default=8.0)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    ids = read_ids(root / args.split_file)
    if not ids:
        raise RuntimeError("Training split is empty.")

    sums = np.zeros(5, dtype=np.float64)
    sums_sq = np.zeros(5, dtype=np.float64)
    counts = np.zeros(5, dtype=np.int64)
    class_counts = np.zeros(3, dtype=np.int64)

    for index, sample_id in enumerate(ids, start=1):
        label_path = root / "train" / "label" / f"{sample_id}.tif"
        with rasterio.open(label_path) as src_l:
            label = src_l.read(1)
        class_counts += np.bincount(label[label != IGNORE], minlength=3)[:3]

        for time_dir in ("A", "B"):
            image_path = root / "train" / time_dir / f"{sample_id}.tif"
            with rasterio.open(image_path) as src:
                arr = src.read().astype(np.float64)
                valid = np.all(np.isfinite(arr), axis=0) & (label != IGNORE)
                if src.nodata is not None and np.isfinite(src.nodata):
                    valid &= ~np.all(np.isclose(arr, src.nodata), axis=0)
                for band in range(5):
                    values = arr[band][valid]
                    sums[band] += values.sum(dtype=np.float64)
                    sums_sq[band] += np.square(values, dtype=np.float64).sum(dtype=np.float64)
                    counts[band] += values.size
        if index % 250 == 0 or index == len(ids):
            print(f"Stats: {index}/{len(ids)}")

    if np.any(counts == 0):
        raise RuntimeError(f"At least one band has no valid train pixels: counts={counts.tolist()}")
    means = sums / counts
    variances = np.maximum(sums_sq / counts - means**2, 0.0)
    stds = np.sqrt(variances)
    stds[stds < 1e-8] = 1.0

    total = class_counts.sum()
    frequencies = class_counts / total
    # Stable, bounded inverse-square-root weighting.
    raw_weights = 1.0 / np.sqrt(np.maximum(frequencies, 1e-12))
    weights = raw_weights / raw_weights.mean()
    weights = np.clip(weights, 0.25, args.max_weight)
    weights = weights / weights.mean()

    payload = {
        "band_order": ["Green", "Red", "NIR", "SWIR1", "SWIR2"],
        "train_samples": len(ids),
        "mean": means.tolist(),
        "std": stds.tolist(),
        "valid_values_per_band": counts.tolist(),
        "class_names": ["stable", "erosion", "deposition"],
        "class_pixel_counts": class_counts.tolist(),
        "class_frequencies": frequencies.tolist(),
        "class_weights_inverse_sqrt_normalized": weights.tolist(),
        "fill_values_for_nodata": means.tolist(),
        "notes": [
            "Statistics use only the train split and pixels whose label is not 255.",
            "A and B observations are pooled for normalization.",
            "Weights are bounded inverse-square-root frequency weights, normalized to mean 1.",
        ],
    }
    output = root / args.output
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print("Saved:", output)


if __name__ == "__main__":
    main()
