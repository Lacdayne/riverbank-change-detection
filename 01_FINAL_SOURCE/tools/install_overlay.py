#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_tree(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to replace existing overlay: {destination}. Use a fresh checkout.")
    shutil.copytree(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("open_cd_dir")
    parser.add_argument(
        "--bundle-root",
        default=str(Path(__file__).resolve().parents[1]),
    )
    args = parser.parse_args()

    open_cd = Path(args.open_cd_dir).resolve()
    bundle = Path(args.bundle_root).resolve()

    if not (open_cd / "opencd").is_dir():
        raise FileNotFoundError(f"Not an Open-CD checkout: {open_cd}")

    copy_tree(
        bundle / "overlay" / "riverbank_opencd",
        open_cd / "riverbank_opencd",
    )

    project_root = open_cd / "projects" / "vmd_riverbank"
    project_root.mkdir(parents=True, exist_ok=True)

    source_configs = (
        bundle
        / "overlay"
        / "projects"
        / "vmd_riverbank"
        / "configs"
        / "v3"
    )
    destination_configs = project_root / "configs" / "v3"

    copy_tree(source_configs, destination_configs)

    tools_dest = project_root / "tools"
    copy_tree(bundle / "tools", tools_dest)

    for file_name in [
        "MODEL_PROVENANCE.csv",
        "RESEARCH_PROTOCOL.md",
    ]:
        source = bundle / file_name
        if source.exists():
            shutil.copy2(source, project_root / file_name)

    print("[PASS] Installed:", open_cd / "riverbank_opencd")
    print("[PASS] Installed configs:", destination_configs)
    print("[PASS] Installed tools:", tools_dest)


if __name__ == "__main__":
    main()
