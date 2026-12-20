#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an Open-CD-ready multispectral riverbank change-detection dataset.

Input
-----
* Annual six-band Sentinel-2 GeoTIFFs in this band order:
  Blue, Green, Red, NIR, SWIR1, SWIR2.
* Consecutive-year four-class pseudo-label GeoTIFFs:
  0 stable land, 1 stable water, 2 erosion, 3 deposition, 255 ignore.

Output
------
Open-CD directory layout with five-band A/B inputs and three-class labels::

    OUT/
      train/A, train/B, train/label
      val/A,   val/B,   val/label
      test/A,  test/B,  test/label
      splits/train.txt
      splits/train_balanced.txt
      splits/val.txt
      splits/test.txt
      metadata.csv
      manifest.json

Stored five-band order: Green, Red, NIR, SWIR1, SWIR2.
Output labels: 0 stable, 1 erosion, 2 deposition, 255 ignore.

The default split is calendar-year-disjoint:
  train: 2018-2019, 2019-2020
  drop : 2020-2021
  val  : 2021-2022, 2022-2023
  drop : 2023-2024
  test : 2024-2025, 2025-2026
Thus no calendar year appears in more than one train/val/test split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window

SOURCE_BANDS = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
SELECTED_BAND_INDEXES = (2, 3, 4, 5, 6)  # rasterio 1-based
OUTPUT_BANDS = ("Green", "Red", "NIR", "SWIR1", "SWIR2")
OUTPUT_NODATA = -9999.0
IGNORE_LABEL = 255

DEFAULT_PAIR_SPLIT: Dict[Tuple[int, int], str] = {
    (2018, 2019): "train",
    (2019, 2020): "train",
    (2020, 2021): "drop",
    (2021, 2022): "val",
    (2022, 2023): "val",
    (2023, 2024): "drop",
    (2024, 2025): "test",
    (2025, 2026): "test",
}


@dataclass(frozen=True)
class PatchRecord:
    sample_id: str
    split: str
    year_a: int
    year_b: int
    row: int
    col: int
    valid_ratio: float
    analysis_coverage_ratio: float
    stable_px: int
    erosion_px: int
    deposition_px: int
    ignore_px: int
    change_fraction_valid: float
    file_a: str
    file_b: str
    file_label: str


def grid_signature(src: rasterio.io.DatasetReader) -> Tuple:
    return str(src.crs), tuple(src.transform), int(src.width), int(src.height)


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def find_year_file(directory: Path, year: int, pattern: str) -> Path:
    expected = directory / pattern.format(year=year)
    if expected.is_file():
        return expected
    candidates = sorted(directory.glob(f"*{year}*.tif"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Year {year}: expected {expected.name} or exactly one matching TIFF; "
            f"found {len(candidates)}: {[p.name for p in candidates]}"
        )
    return candidates[0]


def find_label_file(directory: Path, year_a: int, year_b: int, pattern: str) -> Path:
    expected = directory / pattern.format(year_a=year_a, year_b=year_b)
    if expected.is_file():
        return expected
    candidates = sorted(directory.glob(f"*{year_a}*{year_b}*.tif"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Pair {year_a}-{year_b}: expected {expected.name} or exactly one matching TIFF; "
            f"found {len(candidates)}: {[p.name for p in candidates]}"
        )
    return candidates[0]


def parse_pair_split(path: Optional[Path]) -> Dict[Tuple[int, int], str]:
    if path is None:
        return dict(DEFAULT_PAIR_SPLIT)
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: Dict[Tuple[int, int], str] = {}
    for key, split in payload.items():
        parts = key.replace("-", "_").split("_")
        if len(parts) != 2:
            raise ValueError(f"Invalid pair key: {key!r}")
        split = str(split).lower().strip()
        if split not in {"train", "val", "test", "drop"}:
            raise ValueError(f"Invalid split {split!r} for pair {key}")
        result[(int(parts[0]), int(parts[1]))] = split
    return result


def robust_valid_mask(
    arr: np.ndarray,
    raster_nodata: Optional[float],
    input_nodata: Optional[float],
) -> np.ndarray:
    """Pixel is valid only when every selected band is finite and informative."""
    valid = np.all(np.isfinite(arr), axis=0)
    if raster_nodata is not None and np.isfinite(raster_nodata):
        valid &= ~np.any(np.isclose(arr, raster_nodata), axis=0)
    if input_nodata is not None and np.isfinite(input_nodata):
        valid &= ~np.any(np.isclose(arr, input_nodata), axis=0)
    return valid


def remap_label(raw: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    out = np.full(raw.shape, IGNORE_LABEL, dtype=np.uint8)
    valid = np.isfinite(raw)
    if nodata is not None and np.isfinite(nodata):
        valid &= ~np.isclose(raw, nodata)
    out[valid & np.isin(raw, (0, 1))] = 0
    out[valid & (raw == 2)] = 1
    out[valid & (raw == 3)] = 2
    out[raw == IGNORE_LABEL] = IGNORE_LABEL
    return out


def read_analysis_mask(path: Optional[Path], ref_src) -> Optional[np.ndarray]:
    if path is None:
        return None
    with rasterio.open(path) as src:
        if grid_signature(src) != grid_signature(ref_src):
            raise ValueError("Analysis mask grid does not match annual composite grid.")
        return src.read(1) > 0


def write_image(path: Path, arr: np.ndarray, profile: dict, transform, scale: float) -> None:
    out = arr.astype(np.float32, copy=True) * np.float32(scale)
    out[~np.isfinite(out)] = OUTPUT_NODATA
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        height=out.shape[1],
        width=out.shape[2],
        count=out.shape[0],
        dtype="float32",
        transform=transform,
        nodata=OUTPUT_NODATA,
        tiled=True,
        blockxsize=min(256, out.shape[2]),
        blockysize=min(256, out.shape[1]),
        compress="deflate",
        predictor=3,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(out)
        for index, name in enumerate(OUTPUT_BANDS, start=1):
            dst.set_band_description(index, name)


def write_label(path: Path, label: np.ndarray, profile: dict, transform) -> None:
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        height=label.shape[0],
        width=label.shape[1],
        count=1,
        dtype="uint8",
        transform=transform,
        nodata=IGNORE_LABEL,
        tiled=True,
        blockxsize=min(256, label.shape[1]),
        blockysize=min(256, label.shape[0]),
        compress="deflate",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(label.astype(np.uint8), 1)
        dst.set_band_description(1, "stable_erosion_deposition")


def ensure_layout(root: Path) -> None:
    for split in ("train", "val", "test"):
        for subdir in ("A", "B", "label"):
            (root / split / subdir).mkdir(parents=True, exist_ok=True)
    (root / "splits").mkdir(parents=True, exist_ok=True)


def duplicate_factor(record: PatchRecord, valid_pixels: int) -> int:
    """Moderate oversampling for sparse directional-change patches.

    The model still sees all stable pixels; this only changes how often a patch is
    sampled. Class-weighted loss remains the primary pixel-imbalance treatment.
    """
    change = record.erosion_px + record.deposition_px
    if valid_pixels <= 0 or change <= 0:
        return 1
    fraction = change / valid_pixels
    if fraction >= 0.01:
        return 4
    if fraction >= 0.002:
        return 3
    return 2


def validate_calendar_year_disjoint(pair_split: Dict[Tuple[int, int], str]) -> Dict[str, Sequence[int]]:
    years_by_split = defaultdict(set)
    for (year_a, year_b), split in pair_split.items():
        if split in {"train", "val", "test"}:
            years_by_split[split].update((year_a, year_b))
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = years_by_split[left] & years_by_split[right]
        if overlap:
            raise ValueError(
                f"Calendar-year leakage between {left} and {right}: {sorted(overlap)}. "
                "Insert drop boundary pairs or revise pair_split.json."
            )
    return {key: sorted(value) for key, value in years_by_split.items()}


def iter_positions(height: int, width: int, patch_size: int, stride: int) -> Iterable[Tuple[int, int]]:
    for row in range(0, height - patch_size + 1, stride):
        for col in range(0, width - patch_size + 1, stride):
            yield row, col


def build(args: argparse.Namespace) -> Tuple[list[PatchRecord], dict]:
    annual_dir = Path(args.annual_dir)
    label_dir = Path(args.label_dir)
    output_dir = Path(args.output_dir)
    pair_split = parse_pair_split(Path(args.pair_split_json) if args.pair_split_json else None)
    years_by_split = validate_calendar_year_disjoint(pair_split)

    if args.reset and output_dir.exists():
        shutil.rmtree(output_dir)
    ensure_layout(output_dir)

    all_years = sorted({year for pair in pair_split for year in pair})
    annual_files = {
        year: find_year_file(annual_dir, year, args.annual_pattern) for year in all_years
    }

    reference_signature = None
    for year, path in annual_files.items():
        with rasterio.open(path) as src:
            if src.count != 6:
                raise ValueError(f"{path}: expected six bands, found {src.count}.")
            signature = grid_signature(src)
            if reference_signature is None:
                reference_signature = signature
            elif signature != reference_signature:
                raise ValueError(
                    f"Annual grid mismatch at {year}: {signature} != {reference_signature}. "
                    "Do not crop images to hide grid errors."
                )

    records: list[PatchRecord] = []
    pair_report = []
    class_counts_by_split = defaultdict(Counter)
    split_ids: Dict[str, list[str]] = {"train": [], "val": [], "test": []}
    balanced_train_ids: list[str] = []

    for (year_a, year_b), split in sorted(pair_split.items()):
        if split == "drop":
            pair_report.append({"year_a": year_a, "year_b": year_b, "split": split, "patches": 0})
            print(f"DROP boundary pair {year_a}-{year_b}")
            continue

        path_a = annual_files[year_a]
        path_b = annual_files[year_b]
        path_label = find_label_file(label_dir, year_a, year_b, args.label_pattern)
        stride = args.train_stride if split == "train" else args.eval_stride
        accepted = 0
        rejected_valid = 0
        rejected_coverage = 0

        with rasterio.open(path_a) as src_a, rasterio.open(path_b) as src_b, rasterio.open(path_label) as src_l:
            if not (grid_signature(src_a) == grid_signature(src_b) == grid_signature(src_l)):
                raise ValueError(f"{year_a}-{year_b}: A/B/label grids are not identical.")
            analysis_mask_full = read_analysis_mask(
                Path(args.analysis_mask_raster) if args.analysis_mask_raster else None,
                src_a,
            )

            for row, col in iter_positions(src_a.height, src_a.width, args.patch_size, stride):
                window = Window(col, row, args.patch_size, args.patch_size)
                raw_a = src_a.read(SELECTED_BAND_INDEXES, window=window).astype(np.float32)
                raw_b = src_b.read(SELECTED_BAND_INDEXES, window=window).astype(np.float32)
                raw_label = src_l.read(1, window=window)

                valid_a = robust_valid_mask(raw_a, src_a.nodata, args.input_nodata)
                valid_b = robust_valid_mask(raw_b, src_b.nodata, args.input_nodata)
                label = remap_label(raw_label, src_l.nodata)

                if analysis_mask_full is None:
                    analysis = valid_a | valid_b | (label != IGNORE_LABEL)
                else:
                    analysis = analysis_mask_full[
                        row : row + args.patch_size,
                        col : col + args.patch_size,
                    ]

                analysis_pixels = int(analysis.sum())
                if analysis_pixels == 0:
                    rejected_coverage += 1
                    continue
                coverage_ratio = analysis_pixels / analysis.size
                if coverage_ratio < args.min_analysis_coverage:
                    rejected_coverage += 1
                    continue

                # A pixel is trainable only inside the analysis zone and when
                # both dates have valid multispectral data.
                pair_valid = valid_a & valid_b
                label[~analysis] = IGNORE_LABEL
                label[~pair_valid] = IGNORE_LABEL
                valid_ratio = float((pair_valid & analysis).sum() / analysis_pixels)
                if valid_ratio < args.min_valid_ratio:
                    rejected_valid += 1
                    continue

                stable_px = int(np.count_nonzero(label == 0))
                erosion_px = int(np.count_nonzero(label == 1))
                deposition_px = int(np.count_nonzero(label == 2))
                ignore_px = int(np.count_nonzero(label == IGNORE_LABEL))
                valid_label_px = stable_px + erosion_px + deposition_px
                if valid_label_px == 0:
                    rejected_valid += 1
                    continue
                if split == "train" and args.require_train_change and erosion_px + deposition_px == 0:
                    continue

                sample_id = f"VMD_{year_a}_{year_b}_r{row:05d}_c{col:05d}"
                filename = f"{sample_id}.tif"
                split_dir = output_dir / split
                transform = src_a.window_transform(window)

                # Convert every invalid pixel to nodata before storage.
                raw_a[:, ~valid_a] = np.nan
                raw_b[:, ~valid_b] = np.nan
                write_image(split_dir / "A" / filename, raw_a, src_a.profile, transform, args.source_scale)
                write_image(split_dir / "B" / filename, raw_b, src_b.profile, transform, args.source_scale)
                write_label(split_dir / "label" / filename, label, src_l.profile, transform)

                record = PatchRecord(
                    sample_id=sample_id,
                    split=split,
                    year_a=year_a,
                    year_b=year_b,
                    row=row,
                    col=col,
                    valid_ratio=round(valid_ratio, 6),
                    analysis_coverage_ratio=round(coverage_ratio, 6),
                    stable_px=stable_px,
                    erosion_px=erosion_px,
                    deposition_px=deposition_px,
                    ignore_px=ignore_px,
                    change_fraction_valid=round((erosion_px + deposition_px) / valid_label_px, 8),
                    file_a=f"{split}/A/{filename}",
                    file_b=f"{split}/B/{filename}",
                    file_label=f"{split}/label/{filename}",
                )
                records.append(record)
                split_ids[split].append(sample_id)
                class_counts_by_split[split].update(
                    {0: stable_px, 1: erosion_px, 2: deposition_px, 255: ignore_px}
                )
                if split == "train":
                    balanced_train_ids.extend(
                        [sample_id] * duplicate_factor(record, valid_label_px)
                    )
                accepted += 1

        pair_report.append(
            {
                "year_a": year_a,
                "year_b": year_b,
                "split": split,
                "patches": accepted,
                "rejected_low_pair_validity": rejected_valid,
                "rejected_low_analysis_coverage": rejected_coverage,
            }
        )
        print(f"{year_a}-{year_b} [{split}] -> {accepted} patches")

    if not records:
        raise RuntimeError("No patches were created. Check paths, grids and thresholds.")

    for split, ids in split_ids.items():
        (output_dir / "splits" / f"{split}.txt").write_text(
            "\n".join(ids) + ("\n" if ids else ""), encoding="utf-8"
        )
    (output_dir / "splits" / "train_balanced.txt").write_text(
        "\n".join(balanced_train_ids) + ("\n" if balanced_train_ids else ""),
        encoding="utf-8",
    )

    metadata_path = output_dir / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)

    manifest = {
        "dataset_name": "VMD-RiverBank-OpenCD-5Band-3Class",
        "builder_version": "1.1.0",
        "source_band_order": list(SOURCE_BANDS),
        "stored_band_order": list(OUTPUT_BANDS),
        "stored_dtype": "float32 reflectance",
        "source_scale_applied": float(args.source_scale),
        "input_nodata": args.input_nodata,
        "output_nodata": OUTPUT_NODATA,
        "raw_label_mapping": {
            "0": "stable_land",
            "1": "stable_water",
            "2": "erosion",
            "3": "deposition",
            "255": "ignore",
        },
        "output_label_mapping": {
            "0": "stable",
            "1": "erosion",
            "2": "deposition",
            "255": "ignore",
        },
        "label_interpretation": "agreement_with_pseudo_labels_not_field_ground_truth_accuracy",
        "patch_size": args.patch_size,
        "train_stride": args.train_stride,
        "eval_stride": args.eval_stride,
        "min_valid_ratio": args.min_valid_ratio,
        "min_analysis_coverage": args.min_analysis_coverage,
        "calendar_years_by_split": years_by_split,
        "pair_report": pair_report,
        "sample_counts": {split: len(ids) for split, ids in split_ids.items()},
        "balanced_train_entries": len(balanced_train_ids),
        "class_pixel_counts": {
            split: {str(key): int(value) for key, value in counts.items()}
            for split, counts in class_counts_by_split.items()
        },
        "source_files": {
            "annual": {str(year): str(path) for year, path in annual_files.items()},
            "labels": str(label_dir),
            "analysis_mask": args.analysis_mask_raster,
        },
        "metadata_sha256": sha256(metadata_path),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("DONE", manifest["sample_counts"], "total=", len(records))
    return records, manifest


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-dir", required=True)
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--annual-pattern", default="composite_corridor_s2_{year}.tif")
    parser.add_argument("--label-pattern", default="change_{year_a}_{year_b}.tif")
    parser.add_argument("--pair-split-json", default=None)
    parser.add_argument("--analysis-mask-raster", default=None)
    parser.add_argument("--patch-size", type=int, default=384)
    parser.add_argument("--train-stride", type=int, default=192)
    parser.add_argument("--eval-stride", type=int, default=384)
    parser.add_argument("--min-valid-ratio", type=float, default=0.90)
    parser.add_argument("--min-analysis-coverage", type=float, default=0.10)
    parser.add_argument("--input-nodata", type=float, default=0.0)
    parser.add_argument("--source-scale", type=float, default=0.0001)
    parser.add_argument("--require-train-change", action="store_true")
    parser.add_argument("--reset", action="store_true")
    return parser


if __name__ == "__main__":
    build(make_parser().parse_args())
