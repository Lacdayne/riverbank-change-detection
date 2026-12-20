#!/usr/bin/env python3
from pathlib import Path
import argparse

import numpy as np
import rasterio
from scipy.ndimage import binary_erosion, binary_dilation


def find_label(directory: Path, year_a: int, year_b: int) -> Path:
    candidates = sorted(directory.rglob(f"*{year_a}*{year_b}*.tif"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one label for {year_a}-{year_b}; found {candidates}"
        )
    return candidates[0]


def water_masks(raw: np.ndarray):
    # Raw pseudo-label convention:
    # 0 stable land, 1 stable water, 2 erosion, 3 deposition, 255 ignore.
    water_a = (raw == 1) | (raw == 3)
    water_b = (raw == 1) | (raw == 2)
    return water_a, water_b


def boundary(mask: np.ndarray) -> np.ndarray:
    return mask ^ binary_erosion(mask, iterations=1, border_value=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dilation-pixels", type=int, default=30)
    args = parser.parse_args()

    label_dir = Path(args.label_dir)
    output = Path(args.output)

    train_pairs = [(2019, 2020), (2020, 2021)]

    union_boundary = None
    reference_profile = None

    for year_a, year_b in train_pairs:
        path = find_label(label_dir, year_a, year_b)

        with rasterio.open(path) as src:
            raw = src.read(1)
            profile = src.profile.copy()

        water_a, water_b = water_masks(raw)
        pair_boundary = boundary(water_a) | boundary(water_b)

        if union_boundary is None:
            union_boundary = pair_boundary
            reference_profile = profile
        else:
            if union_boundary.shape != pair_boundary.shape:
                raise ValueError("Train label shapes do not match.")
            union_boundary |= pair_boundary

    zone = binary_dilation(
        union_boundary,
        iterations=args.dilation_pixels,
    ).astype(np.uint8)

    reference_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=0,
        compress="deflate",
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(output, "w", **reference_profile) as dst:
        dst.write(zone, 1)
        dst.set_band_description(1, "train_only_bank_zone_300m")

    print("Output:", output)
    print("Zone pixels:", int(zone.sum()))
    print("Zone fraction:", float(zone.mean()))


if __name__ == "__main__":
    main()
