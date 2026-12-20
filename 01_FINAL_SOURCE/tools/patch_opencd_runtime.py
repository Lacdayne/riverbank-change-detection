#!/usr/bin/env python3
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("open_cd_dir")
    args = parser.parse_args()

    root = Path(args.open_cd_dir).resolve()
    init_path = root / "opencd" / "models" / "backbones" / "__init__.py"

    if not init_path.exists():
        raise FileNotFoundError(init_path)

    text = init_path.read_text(encoding="utf-8")

    old = "from .vit_tuner import VisionTransformerTurner"
    marker = "# OPTIONAL_PEFT_PATCH_FOR_RIVERBANK"

    if marker in text:
        print("[PASS] Optional PEFT patch already present.")
        return

    if old not in text:
        print("[INFO] vit_tuner import not found; no patch required.")
        return

    replacement = """# OPTIONAL_PEFT_PATCH_FOR_RIVERBANK
try:
    from .vit_tuner import VisionTransformerTurner
except ModuleNotFoundError as exc:
    if exc.name != "peft":
        raise
    VisionTransformerTurner = None
"""

    init_path.write_text(
        text.replace(old, replacement),
        encoding="utf-8",
    )

    print("[PASS] Patched optional PEFT import:", init_path)


if __name__ == "__main__":
    main()
