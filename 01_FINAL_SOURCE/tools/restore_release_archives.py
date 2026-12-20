#!/usr/bin/env python3
"""Extract the saved V3 release ZIPs for inspection, without overwriting files.

Checkpoint evaluation uses the original ZIPs directly from 05_RELEASES/;
extraction with this utility is optional and is not a model verification step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath


def find_bundle_root(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else list(Path(__file__).resolve().parents)
    for path in candidates:
        root = path.expanduser().resolve()
        if (root / "01_FINAL_SOURCE" / "MODEL_REGISTRY_FINAL.json").is_file():
            return root
    raise FileNotFoundError("Cannot locate V3 bundle. Pass --bundle-root <RiverBank bundle>.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive_path: Path, destination: Path) -> int:
    with zipfile.ZipFile(archive_path) as archive:
        names = set()
        for info in archive.infolist():
            name = info.filename
            posix = PurePosixPath(name)
            windows = PureWindowsPath(name)
            # Reject traversal, absolute paths, Windows drives/streams and symlinks.
            if (not name or "\\" in name or posix.is_absolute() or windows.drive
                    or windows.root or ".." in posix.parts
                    or any(":" in part for part in posix.parts)
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"Unsafe ZIP member in {archive_path.name}: {name}")
            # Windows treats names case-insensitively and trims trailing spaces/dots.
            if any(part.rstrip(" .") != part for part in posix.parts):
                raise ValueError(f"Unsafe trailing space/dot in ZIP member: {name}")
            normalized = str(posix).casefold()
            if normalized in names:
                raise ValueError(f"Duplicate ZIP member: {name}")
            names.add(normalized)
        archive.extractall(destination)
        return sum(1 for info in archive.infolist() if not info.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, help="Root containing 01_FINAL_SOURCE")
    parser.add_argument("--archive-dir", type=Path, help="ZIP source folder (default: <bundle>/05_RELEASES)")
    parser.add_argument("--output-root", type=Path, help="Extraction folder (default: <bundle>/restored_releases)")
    parser.add_argument("--models", nargs="+", help="Model keys, e.g. snunet bit (default: all six)")
    args = parser.parse_args()
    root = find_bundle_root(args.bundle_root)
    registry = json.loads((root / "01_FINAL_SOURCE" / "MODEL_REGISTRY_FINAL.json").read_text(encoding="utf-8"))
    assets = json.loads((root / "05_RELEASES" / "checksums.json").read_text(encoding="utf-8"))
    keys = args.models or list(registry)
    if len(set(keys)) != len(keys) or any(key not in registry for key in keys):
        parser.error(f"Choose unique model keys from: {', '.join(registry)}")
    source = (args.archive_dir or root / "05_RELEASES").expanduser().resolve()
    output = (args.output_root or root / "restored_releases").expanduser().resolve()
    status_path = output / "RIVERBANK_RESTORE_STATUS.json"
    plans = []
    for key in keys:
        info = registry[key]
        filename = Path(info["release_archive"]).name
        archive = source / filename
        destination = output / archive.stem
        plans.append((key, info, archive, destination))
    missing = [str(p[2]) for p in plans if not p[2].is_file()]
    if missing:
        raise FileNotFoundError("Missing release ZIP(s). Download them first into the archive folder:\n" + "\n".join(missing))
    existing = [p for p in [status_path, *[item[3] for item in plans]] if p.exists() or p.is_symlink()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite {existing[0]}. Choose a new --output-root.")
    output.mkdir(parents=True, exist_ok=True)
    status = {}
    # Stage extraction first so malformed ZIPs do not leave partially restored models.
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=output) as temporary:
        stage = Path(temporary)
        for key, info, archive, destination in plans:
            if archive.stat().st_size != assets[key]["size"] or sha256_file(archive) != assets[key]["sha256"]:
                raise ValueError(f"Release checksum mismatch: {archive}")
            temp_dest = stage / destination.name
            temp_dest.mkdir()
            count = safe_extract(archive, temp_dest)
            expected_config = Path(info["config"]).name
            expected_checkpoint = f"best_rb_Score_selection_epoch_{info['best_epoch']}.pth"
            for filename in (expected_config, expected_checkpoint):
                if not (temp_dest / filename).is_file():
                    raise ValueError(f"Missing expected file {filename} in {archive.name}")
            status[key] = {"archive": str(archive), "sha256": sha256_file(archive),
                           "destination": str(destination), "files": count,
                           "config": expected_config, "checkpoint": expected_checkpoint}
        for _, _, _, destination in plans:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Destination already exists: {destination}")
        for _, _, _, destination in plans:
            (stage / destination.name).rename(destination)
            print("[PASS] Restored:", destination)
    with status_path.open("x", encoding="utf-8") as stream:
        json.dump(status, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("[PASS] Restore status:", status_path)
    print("[INFO] Extraction and expected filenames checked; SHA-256 matched the supplied V3 archive manifest.")
    print("[INFO] No checkpoint deserialization, inference or metric verification performed.")
    print("[INFO] Generate benchmark figures separately with generate_benchmark_figures.py.")


if __name__ == "__main__":
    main()
