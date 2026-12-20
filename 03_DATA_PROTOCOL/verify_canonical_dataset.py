#!/usr/bin/env python3
"""Verify canonical split identity and file coverage (not raster byte identity)."""
from pathlib import Path
import argparse, json


def ids(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify(root, canonical):
    marker = root / "DATASET_IDENTITY.json"
    if (root / "CANONICAL_MISMATCH.json").exists() or (marker.is_file() and json.loads(marker.read_text()).get("not_canonical")):
        raise ValueError("Explicit variant dataset: cannot certify historical V3 benchmark.")
    for name, split in (("train.txt", "train"), ("val.txt", "val"), ("test.txt", "test"), ("train_v3_balanced.txt", None)):
        actual = ids(root / "splits" / name)
        expected = ids(canonical / name)
        if actual != expected:
            raise ValueError(f"CANONICAL_MISMATCH: {name}; actual={len(actual)}, expected={len(expected)}")
        if split:
            for folder in ("A", "B", "label"):
                paths = {p.stem for p in (root / split / folder).glob("*.tif")}
                if paths != set(expected):
                    raise ValueError(f"File coverage mismatch: {split}/{folder}")
        print(name, len(actual))
    print("[PASS] Canonical split IDs and raster file names match. Raster contents not verified by this check.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_root", nargs="?", type=Path, default=Path("/kaggle/working/VMD-RiverBank-OpenCD-V3"))
    args = p.parse_args()
    verify(args.data_root, Path(__file__).resolve().parent / "canonical_splits")
