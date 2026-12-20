#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from mmengine import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint

import opencd  # noqa: F401
import riverbank_opencd  # noqa: F401
from opencd.registry import DATASETS, MODELS


ROOT = Path(os.environ["RB_RELEASE_ROOT"])

DATA_ROOT = Path(os.environ["RB_DATA_ROOT"])
OUT_ROOT = Path(os.environ["RB_OUTPUT_ROOT"])
OUT_ROOT.mkdir(parents=True, exist_ok=False)

MODEL_SPECS = {
    "BIT": {
        "release": ROOT / "BIT_V3B_FULL100_RELEASE",
        "config": "bit_v3b_precision_balanced.py",
    },
    "FC-EF": {
        "release": ROOT / "FC_EF_V3B_FULL100_RELEASE",
        "config": "fc_ef_v3b_precision_balanced.py",
    },
    "FC-Siam-Diff": {
        "release": ROOT / "FC_SIAM_DIFF_V3B_FULL100_RELEASE",
        "config": "fc_siam_diff_v3b_precision_balanced.py",
    },
    "SNUNet-CD": {
        "release": ROOT / "SNUNET_V3B_FULL100_RELEASE",
        "config": "snunet_v3b_precision_balanced.py",
    },
    "ChangeFormer": {
        "release": ROOT / "CHANGEFORMER_MIT_B0_V3B_FULL100_RELEASE",
        "config": "changeformer_mit_b0_v3b_precision_balanced.py",
    },
    "TinyCD-MS3": {
        "release": ROOT / "TINYCD_MS3_V3B_FULL100_RELEASE",
        "config": "tinycd_ms3_v3b_precision_balanced.py",
    },
}

PERIOD_SPLITS = {
    "2024-2025": "test_2024_2025.txt",
    "2025-2026": "test_2025_2026.txt",
}

PALETTE = {
    0: np.array([150, 150, 150], dtype=np.uint8),
    1: np.array([220, 55, 55], dtype=np.uint8),
    2: np.array([65, 115, 235], dtype=np.uint8),
    255: np.array([255, 255, 255], dtype=np.uint8),
}

MODEL_ORDER = list(MODEL_SPECS.keys())


def read_split(split_name: str) -> list[str]:
    path = DATA_ROOT / "splits" / split_name
    if not path.exists():
        raise FileNotFoundError(path)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_raster(folder: Path, patch_id: str) -> Path:
    candidates = [
        folder / f"{patch_id}.tif",
        folder / f"{patch_id}.tiff",
        folder / patch_id,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(folder.glob(f"{patch_id}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Cannot find raster for {patch_id} in {folder}")


def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def stretch_rgb(array_chw: np.ndarray) -> np.ndarray:
    # Backward-compatible single-image display, NIR/Red/Green, excluding nodata.
    from inference import false_color_pair
    valid=np.isfinite(array_chw).all(axis=0)&~np.isclose(array_chw,-9999).any(axis=0)
    return false_color_pair(array_chw,array_chw,valid)[0]



def colorize(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask).squeeze()
    output = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for value, color in PALETTE.items():
        output[mask == value] = color
    return output


def label_stats(patch_id: str) -> dict:
    label_path = find_raster(DATA_ROOT / "test" / "label", patch_id)
    label = read_raster(label_path)[0]
    valid = label != 255
    stable = int(np.sum((label == 0) & valid))
    erosion = int(np.sum((label == 1) & valid))
    deposition = int(np.sum((label == 2) & valid))
    change = erosion + deposition
    balance = abs(math.log((erosion + 1) / (deposition + 1)))
    return {
        "patch_id": patch_id,
        "stable": stable,
        "erosion": erosion,
        "deposition": deposition,
        "change": change,
        "balance": balance,
    }


def choose_examples(patch_ids: list[str]) -> list[dict]:
    records = [label_stats(patch_id) for patch_id in patch_ids]
    chosen: list[dict] = []
    used: set[str] = set()

    def add_top(name: str, key: str, count: int) -> None:
        candidates = sorted(records, key=lambda item: item[key], reverse=True)
        added = 0
        for item in candidates:
            if item["patch_id"] in used or item["change"] <= 0:
                continue
            record = dict(item)
            record["category"] = name
            chosen.append(record)
            used.add(item["patch_id"])
            added += 1
            if added >= count:
                break

    add_top("erosion_high", "erosion", 2)
    add_top("deposition_high", "deposition", 2)

    mixed_candidates = sorted(
        [item for item in records if item["change"] > 0 and item["patch_id"] not in used],
        key=lambda item: (item["balance"], -item["change"]),
    )
    if mixed_candidates:
        record = dict(mixed_candidates[0])
        record["category"] = "mixed"
        chosen.append(record)
        used.add(record["patch_id"])

    return chosen


def locate_checkpoint(release_dir: Path) -> Path:
    epochs = {"BIT":59,"FC_EF":49,"FC_SIAM_DIFF":77,"SNUNET":47,"CHANGEFORMER_MIT_B0":71,"TINYCD_MS3":75}
    key = release_dir.name.removesuffix("_V3B_FULL100_RELEASE")
    if key not in epochs: raise ValueError(f"Unknown release: {release_dir}")
    hits = list(release_dir.rglob(f"best_rb_Score_selection_epoch_{epochs[key]}.pth"))
    if len(hits)!=1: raise ValueError(f"Expected exactly one checkpoint: {hits}")
    return hits[0]



def build_model_and_dataset(model_name: str, split_name: str):
    spec = MODEL_SPECS[model_name]
    release_dir = spec["release"]
    config_path = release_dir / spec["config"]
    if not config_path.exists():
        matches = list(release_dir.rglob(spec["config"]))
        if not matches:
            raise FileNotFoundError(config_path)
        config_path = matches[0]

    checkpoint_path = locate_checkpoint(release_dir)
    cfg = Config.fromfile(str(config_path))
    cfg.test_dataloader.dataset.data_root = str(DATA_ROOT)
    cfg.test_dataloader.dataset.ann_file = f"splits/{split_name}"

    init_default_scope("opencd")
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu", strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    return model, dataset


def predict(model, dataset, index: int) -> np.ndarray:
    sample = dataset[index]
    batch = pseudo_collate([sample])
    processed = model.data_preprocessor(batch, training=False)
    inputs = processed["inputs"].to(next(model.parameters()).device)
    with torch.no_grad():
        output = model.predict(inputs, processed["data_samples"])
    prediction = output[0].pred_sem_seg.data.squeeze().detach().cpu().numpy()
    return prediction.astype(np.uint8)


def raw_inputs(patch_id: str):
    from inference import read_pair, false_color_pair
    a,b,valid=read_pair(find_raster(DATA_ROOT/"test"/"A",patch_id),find_raster(DATA_ROOT/"test"/"B",patch_id))
    aa,bb=false_color_pair(a,b,valid)
    ref=read_raster(find_raster(DATA_ROOT/"test"/"label",patch_id))[0]
    return aa,bb,ref.astype(np.uint8)



def add_legend(fig) -> None:
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=PALETTE[0] / 255, label="Stable"),
        Patch(facecolor=PALETTE[1] / 255, label="Erosion"),
        Patch(facecolor=PALETTE[2] / 255, label="Deposition"),
        Patch(facecolor=PALETTE[255] / 255, edgecolor="black", label="Ignore"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)


def save_all_model_sample(period: str, record: dict, images: dict, predictions: dict) -> None:
    columns = ["A (NIR/R/G)", "B (NIR/R/G)", "Reference pseudo-label"] + MODEL_ORDER
    fig, axes = plt.subplots(1, len(columns), figsize=(3.0 * len(columns), 3.5))
    axes[0].imshow(images["A"])
    axes[1].imshow(images["B"])
    axes[2].imshow(colorize(images["GT"]))
    for idx, model_name in enumerate(MODEL_ORDER, start=3):
        axes[idx].imshow(colorize(predictions[model_name]))
    for axis, title in zip(axes, columns):
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.suptitle(
        f"{period} | {record['category']} | {record['patch_id']} | "
        f"erosion={record['erosion']:,}, deposition={record['deposition']:,}",
        fontsize=11,
    )
    add_legend(fig)
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_dir = OUT_ROOT / "individual_all_models" / period.replace("-", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{record['category']}_{record['patch_id']}.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_period_sheet(period: str, records: list[dict], cache: dict) -> Path:
    columns = ["A (NIR/R/G)", "B (NIR/R/G)", "Reference pseudo-label"] + MODEL_ORDER
    fig, axes = plt.subplots(
        len(records), len(columns),
        figsize=(2.8 * len(columns), 2.8 * len(records)),
        squeeze=False,
    )
    for row, record in enumerate(records):
        key = (period, record["patch_id"])
        item = cache[key]
        axes[row, 0].imshow(item["A"])
        axes[row, 1].imshow(item["B"])
        axes[row, 2].imshow(colorize(item["GT"]))
        for col, model_name in enumerate(MODEL_ORDER, start=3):
            axes[row, col].imshow(colorize(item["predictions"][model_name]))
        axes[row, 0].set_ylabel(
            f"{record['category']}\n{record['patch_id']}\n"
            f"E={record['erosion']:,} D={record['deposition']:,}",
            fontsize=7,
        )
        for col in range(len(columns)):
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(columns[col], fontsize=9)
    fig.suptitle(f"All-model qualitative comparison — {period}", fontsize=14)
    add_legend(fig)
    plt.tight_layout(rect=[0, 0.025, 1, 0.97])
    path = OUT_ROOT / f"ALL_MODELS_SEQUENTIAL_{period.replace('-', '_')}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_combined_sheet(all_records: dict, cache: dict) -> Path:
    rows = [(period, record) for period, records in all_records.items() for record in records]
    columns = ["A (NIR/R/G)", "B (NIR/R/G)", "Reference pseudo-label"] + MODEL_ORDER
    fig, axes = plt.subplots(
        len(rows), len(columns),
        figsize=(2.7 * len(columns), 2.55 * len(rows)),
        squeeze=False,
    )
    for row, (period, record) in enumerate(rows):
        item = cache[(period, record["patch_id"])]
        axes[row, 0].imshow(item["A"])
        axes[row, 1].imshow(item["B"])
        axes[row, 2].imshow(colorize(item["GT"]))
        for col, model_name in enumerate(MODEL_ORDER, start=3):
            axes[row, col].imshow(colorize(item["predictions"][model_name]))
        axes[row, 0].set_ylabel(
            f"{period}\n{record['category']}\n{record['patch_id']}",
            fontsize=7,
        )
        for col in range(len(columns)):
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(columns[col], fontsize=9)
    fig.suptitle("All-model qualitative comparison across temporal periods", fontsize=15)
    add_legend(fig)
    plt.tight_layout(rect=[0, 0.015, 1, 0.98])
    path = OUT_ROOT / "ALL_MODELS_SEQUENTIAL_BOTH_PERIODS.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_model_sheets(all_records: dict, cache: dict) -> None:
    model_dir = OUT_ROOT / "per_model_sequential"
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = [(period, record) for period, records in all_records.items() for record in records]
    for model_name in MODEL_ORDER:
        fig, axes = plt.subplots(len(rows), 4, figsize=(12, 2.6 * len(rows)), squeeze=False)
        for row, (period, record) in enumerate(rows):
            item = cache[(period, record["patch_id"])]
            axes[row, 0].imshow(item["A"])
            axes[row, 1].imshow(item["B"])
            axes[row, 2].imshow(colorize(item["GT"]))
            axes[row, 3].imshow(colorize(item["predictions"][model_name]))
            axes[row, 0].set_ylabel(f"{period}\n{record['category']}\n{record['patch_id']}", fontsize=7)
            for col, title in enumerate(["A", "B", "Reference pseudo-label", model_name]):
                axes[row, col].axis("off")
                if row == 0:
                    axes[row, col].set_title(title, fontsize=10)
        fig.suptitle(f"Sequential qualitative results — {model_name}", fontsize=14)
        add_legend(fig)
        plt.tight_layout(rect=[0, 0.02, 1, 0.98])
        safe_name = model_name.replace("/", "_").replace(" ", "_")
        fig.savefig(model_dir / f"{safe_name}_SEQUENTIAL_BOTH_PERIODS.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)
    for model_name, spec in MODEL_SPECS.items():
        if not spec["release"].exists():
            raise FileNotFoundError(spec["release"])

    selected: dict[str, list[dict]] = {}
    split_ids: dict[str, list[str]] = {}
    for period, split_name in PERIOD_SPLITS.items():
        patch_ids = read_split(split_name)
        split_ids[period] = patch_ids
        selected[period] = choose_examples(patch_ids)
        print(f"[SELECT] {period}")
        for record in selected[period]:
            print(" ", record["category"], record["patch_id"], record["erosion"], record["deposition"])

    cache: dict = {}
    for period, records in selected.items():
        for record in records:
            a, b, gt = raw_inputs(record["patch_id"])
            cache[(period, record["patch_id"])] = {
                "A": a,
                "B": b,
                "GT": gt,
                "predictions": {},
            }

    for model_name in MODEL_ORDER:
        print("\n" + "=" * 80)
        print("MODEL:", model_name)
        print("=" * 80)
        for period, split_name in PERIOD_SPLITS.items():
            model, dataset = build_model_and_dataset(model_name, split_name)
            index_by_id = {patch_id: index for index, patch_id in enumerate(split_ids[period])}
            for record in selected[period]:
                index = index_by_id[record["patch_id"]]
                pred = predict(model, dataset, index)
                pred = pred.copy()
                pred[cache[(period, record["patch_id"])]["GT"] == 255] = 255
                cache[(period, record["patch_id"])]["predictions"][model_name] = pred
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    with (OUT_ROOT / "selected_examples.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["period", "category", "patch_id", "stable", "erosion", "deposition", "change", "balance"],
        )
        writer.writeheader()
        for period, records in selected.items():
            for record in records:
                writer.writerow({"period": period, **record})

    for period, records in selected.items():
        for record in records:
            item = cache[(period, record["patch_id"])]
            save_all_model_sample(period, record, item, item["predictions"])
        print("[SAVED]", save_period_sheet(period, records, cache))

    print("[SAVED]", save_combined_sheet(selected, cache))
    save_model_sheets(selected, cache)

    readme = (
        "Real model predictions generated from the six saved best checkpoints.\n"
        "Columns: A, B, Reference pseudo-label, BIT, FC-EF, FC-Siam-Diff, SNUNet-CD, ChangeFormer, TinyCD-MS3.\n"
        "Rows are automatically selected high-erosion, high-deposition, and mixed examples for each test period.\n"
    )
    (OUT_ROOT / "README.txt").write_text(readme, encoding="utf-8")
    print("\n[PASS] Output:", OUT_ROOT)


if __name__ == "__main__":
    main()
