#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit an Open-CD VMD RiverBank dataset before training."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rasterio

VALID_LABELS = {0, 1, 2, 255}


def signature(src) -> Tuple:
    return str(src.crs), tuple(src.transform), src.width, src.height


def read_ids(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit(root: Path) -> dict:
    report: Dict = {
        "dataset_root": str(root),
        "status": "PASS",
        "errors": [],
        "warnings": [],
        "splits": {},
        "calendar_years_by_split": {},
    }

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        report["errors"].append("missing_manifest_json")
        manifest = {}
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["calendar_years_by_split"] = manifest.get("calendar_years_by_split", {})

    id_sets = {}
    all_class_counts = Counter()
    for split in ("train", "val", "test"):
        ids = read_ids(root / "splits" / f"{split}.txt")
        id_sets[split] = set(ids)
        split_errors = []
        split_warnings = []
        class_counts = Counter()
        all_zero_images = 0
        nonfinite_images = 0
        grid_mismatch = 0
        missing = 0
        duplicate_ids = len(ids) - len(set(ids))

        if duplicate_ids:
            split_errors.append(f"duplicate_ids={duplicate_ids}")

        for index, sample_id in enumerate(ids, start=1):
            paths = {
                "A": root / split / "A" / f"{sample_id}.tif",
                "B": root / split / "B" / f"{sample_id}.tif",
                "label": root / split / "label" / f"{sample_id}.tif",
            }
            if not all(path.is_file() for path in paths.values()):
                missing += 1
                continue
            try:
                with rasterio.open(paths["A"]) as src_a, rasterio.open(paths["B"]) as src_b, rasterio.open(paths["label"]) as src_l:
                    if src_a.count != 5 or src_b.count != 5 or src_l.count != 1:
                        split_errors.append(f"bad_band_count:{sample_id}")
                    if not (signature(src_a) == signature(src_b) == signature(src_l)):
                        grid_mismatch += 1
                    arr_a = src_a.read().astype(np.float32)
                    arr_b = src_b.read().astype(np.float32)
                    label = src_l.read(1)
                    for arr, src in ((arr_a, src_a), (arr_b, src_b)):
                        valid = np.all(np.isfinite(arr), axis=0)
                        if src.nodata is not None and np.isfinite(src.nodata):
                            valid &= ~np.all(np.isclose(arr, src.nodata), axis=0)
                        if not valid.any():
                            all_zero_images += 1
                        finite_or_nodata = np.all(
                            np.isfinite(arr) | np.isclose(arr, src.nodata), axis=0
                        ) if src.nodata is not None else np.all(np.isfinite(arr), axis=0)
                        if not finite_or_nodata.all():
                            nonfinite_images += 1
                    unique, counts = np.unique(label, return_counts=True)
                    invalid_values = set(map(int, unique.tolist())) - VALID_LABELS
                    if invalid_values:
                        split_errors.append(f"invalid_label_values:{sample_id}:{sorted(invalid_values)}")
                    class_counts.update({int(v): int(c) for v, c in zip(unique, counts)})
            except Exception as exc:  # audit should continue and report all failures
                split_errors.append(f"read_error:{sample_id}:{exc!r}")

            if index % 250 == 0:
                print(f"{split}: audited {index}/{len(ids)}")

        all_class_counts.update(class_counts)
        if missing:
            split_errors.append(f"missing_triplets={missing}")
        if grid_mismatch:
            split_errors.append(f"grid_mismatch={grid_mismatch}")
        if all_zero_images:
            split_errors.append(f"images_without_valid_pixels={all_zero_images}")
        if nonfinite_images:
            split_errors.append(f"unexpected_nonfinite_values={nonfinite_images}")
        if class_counts.get(1, 0) == 0:
            split_errors.append("no_erosion_pixels")
        if class_counts.get(2, 0) == 0:
            split_errors.append("no_deposition_pixels")
        valid_total = class_counts.get(0, 0) + class_counts.get(1, 0) + class_counts.get(2, 0)
        change_fraction = (
            (class_counts.get(1, 0) + class_counts.get(2, 0)) / valid_total
            if valid_total else 0.0
        )
        if change_fraction < 0.0001:
            split_warnings.append("extremely_sparse_change_pixels")

        report["splits"][split] = {
            "samples": len(ids),
            "class_pixel_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
            "change_fraction_valid": change_fraction,
            "errors": split_errors,
            "warnings": split_warnings,
        }
        report["errors"].extend(f"{split}:{item}" for item in split_errors)
        report["warnings"].extend(f"{split}:{item}" for item in split_warnings)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(id_sets[left] & id_sets[right])
        if overlap:
            report["errors"].append(f"sample_id_overlap_{left}_{right}={len(overlap)}")

    years = report.get("calendar_years_by_split", {})
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(set(years.get(left, [])) & set(years.get(right, [])))
        if overlap:
            report["errors"].append(f"calendar_year_overlap_{left}_{right}:{overlap}")

    if all_class_counts.get(1, 0) == 0 or all_class_counts.get(2, 0) == 0:
        report["errors"].append("dataset_missing_directional_change_class")

    report["status"] = "FAIL" if report["errors"] else (
        "PASS_WITH_WARNINGS" if report["warnings"] else "PASS"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root")
    parser.add_argument("--output", default=None)
    parser.add_argument("--allow-warnings", action="store_true")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    report = audit(root)
    output = Path(args.output) if args.output else root / "audit_report.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Saved:", output)
    if report["status"] == "FAIL":
        raise SystemExit(2)
    if report["status"] == "PASS_WITH_WARNINGS" and not args.allow_warnings:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
