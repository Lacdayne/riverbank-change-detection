import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import torch

from mmengine import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint

import opencd
import riverbank_opencd
from opencd.registry import DATASETS, MODELS


PALETTE = {
    0: np.array([155, 155, 155], dtype=np.uint8),
    1: np.array([215, 48, 39], dtype=np.uint8),
    2: np.array([69, 117, 180], dtype=np.uint8),
    255: np.array([255, 255, 255], dtype=np.uint8),
}

LEGEND_HANDLES = [
    Patch(facecolor=PALETTE[0] / 255.0, label="Stable"),
    Patch(facecolor=PALETTE[1] / 255.0, label="Erosion"),
    Patch(facecolor=PALETTE[2] / 255.0, label="Deposition"),
    Patch(facecolor="white", edgecolor="black", label="Ignore"),
]


def mask_to_color(mask):
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for value, color in PALETTE.items():
        out[mask == value] = color
    return out


def read_reflectance(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        nodata = src.nodata
        profile = src.profile.copy()

    invalid = ~np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        invalid |= np.isclose(arr, nodata)
    return arr, invalid, profile


def pair_false_color_nrg(a, b, invalid_a, invalid_b):
    # Stored band order: Green, Red, NIR, SWIR1, SWIR2.
    # Display channels: NIR, Red, Green.
    rgb_a = np.stack([a[2], a[1], a[0]], axis=-1)
    rgb_b = np.stack([b[2], b[1], b[0]], axis=-1)

    valid_a = ~np.any(invalid_a[[2, 1, 0]], axis=0)
    valid_b = ~np.any(invalid_b[[2, 1, 0]], axis=0)

    joined = np.concatenate([rgb_a[valid_a], rgb_b[valid_b]], axis=0)

    if joined.size == 0:
        return np.ones_like(rgb_a), np.ones_like(rgb_b)

    lo = np.percentile(joined, 2, axis=0)
    hi = np.percentile(joined, 98, axis=0)

    def stretch(rgb, valid):
        out = (rgb - lo) / (hi - lo + 1e-6)
        out = np.clip(out, 0, 1)
        out[~valid] = 1.0
        return out

    return stretch(rgb_a, valid_a), stretch(rgb_b, valid_b)


def binary_f1(gt, pred):
    tp = np.count_nonzero(gt & pred)
    fp = np.count_nonzero(~gt & pred)
    fn = np.count_nonzero(gt & ~pred)
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 1.0


def class_f1(gt, pred, cls):
    return binary_f1(gt == cls, pred == cls)


def predict_one(model, dataset, index):
    sample = dataset[index]
    batch = pseudo_collate([sample])
    processed = model.data_preprocessor(batch, training=False)
    inputs = processed["inputs"].to(next(model.parameters()).device)

    with torch.no_grad():
        outputs = model.predict(inputs, processed["data_samples"])

    data_sample = processed["data_samples"][0]
    gt = (
        data_sample.gt_sem_seg.data
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    pred = (
        outputs[0].pred_sem_seg.data
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    return gt, pred


def save_prediction_tif(reference_label_path, prediction, output_path):
    with rasterio.open(reference_label_path) as src:
        profile = src.profile.copy()

    profile.update(
        count=1,
        dtype="uint8",
        nodata=255,
        compress="deflate",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(prediction.astype(np.uint8), 1)


def save_panel(output_path, patch_id, reason, rgb_a, rgb_b, gt, pred, patch_f1):
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14.5, 3.9),
        constrained_layout=True,
    )

    panels = [
        (rgb_a, "A: NIR–Red–Green"),
        (rgb_b, "B: NIR–Red–Green"),
        (mask_to_color(gt), "Reference pseudo-label"),
        (mask_to_color(pred), "SNUNet-CD prediction"),
    ]

    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=12, pad=8)
        ax.axis("off")

    fig.suptitle(
        f"Refined SNUNet-CD | {patch_id} | {reason} | Patch F1-change = {patch_f1:.3f}",
        fontsize=13,
    )
    fig.legend(
        handles=LEGEND_HANDLES,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.savefig(
        output_path,
        dpi=260,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--export-all-panels", action="store_true")
    parser.add_argument("--export-all-pred-tifs", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    cfg = Config.fromfile(str(config_path))
    cfg.test_dataloader.dataset.ann_file = "splits/test.txt"
    cfg.test_dataloader.dataset.data_root = str(Path(args.data_root).resolve())

    data_root = Path(cfg.test_dataloader.dataset.data_root)
    patch_ids = [
        line.strip()
        for line in (
            data_root / "splits" / "test.txt"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    init_default_scope("opencd")
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu", strict=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    assert len(dataset) == len(patch_ids), (len(dataset), len(patch_ids))

    rows = []
    pred_cache = {}

    all_panel_dir = output_dir / "all_test_panels"
    pred_tif_dir = output_dir / "prediction_geotiffs"
    representative_dir = output_dir / "representative_panels"

    all_panel_dir.mkdir(parents=True, exist_ok=True)
    pred_tif_dir.mkdir(parents=True, exist_ok=True)
    representative_dir.mkdir(parents=True, exist_ok=True)

    for index, patch_id in enumerate(patch_ids):
        gt, pred = predict_one(model, dataset, index)

        valid = gt != 255
        gt_change = valid & ((gt == 1) | (gt == 2))
        pred_change = valid & ((pred == 1) | (pred == 2))

        patch_f1_change = binary_f1(gt_change, pred_change)
        patch_f1_erosion = class_f1(gt[valid], pred[valid], 1)
        patch_f1_deposition = class_f1(gt[valid], pred[valid], 2)

        rows.append({
            "index": index,
            "patch_id": patch_id,
            "valid_pixels": int(valid.sum()),
            "gt_change_pixels": int(gt_change.sum()),
            "gt_erosion_pixels": int(np.count_nonzero(gt == 1)),
            "gt_deposition_pixels": int(np.count_nonzero(gt == 2)),
            "patch_f1_change": patch_f1_change,
            "patch_f1_erosion": patch_f1_erosion,
            "patch_f1_deposition": patch_f1_deposition,
        })

        pred_masked = pred.copy()
        pred_masked[~valid] = 255

        if args.export_all_pred_tifs:
            save_prediction_tif(
                data_root / "test" / "label" / f"{patch_id}.tif",
                pred_masked,
                pred_tif_dir / f"{patch_id}_prediction.tif",
            )

        if args.export_all_panels:
            a, invalid_a, _ = read_reflectance(
                data_root / "test" / "A" / f"{patch_id}.tif"
            )
            b, invalid_b, _ = read_reflectance(
                data_root / "test" / "B" / f"{patch_id}.tif"
            )
            rgb_a, rgb_b = pair_false_color_nrg(
                a,
                b,
                invalid_a,
                invalid_b,
            )

            save_panel(
                all_panel_dir / f"{index:03d}_{patch_id}.png",
                patch_id,
                "Full refined test set",
                rgb_a,
                rgb_b,
                gt,
                pred_masked,
                patch_f1_change,
            )

        pred_cache[index] = (gt, pred_masked)

        if (index + 1) % 25 == 0 or index + 1 == len(dataset):
            print(f"Processed {index + 1}/{len(dataset)}")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(
        output_dir / "refined_patch_metrics.csv",
        index=False,
    )

    eligible = metrics_df[
        metrics_df["gt_change_pixels"] >= 20
    ].copy()
    if eligible.empty:
        eligible = metrics_df.copy()

    candidates = [
        (
            "Highest change support",
            int(eligible["gt_change_pixels"].idxmax()),
        ),
        (
            "Highest erosion support",
            int(eligible["gt_erosion_pixels"].idxmax()),
        ),
        (
            "Highest deposition support",
            int(eligible["gt_deposition_pixels"].idxmax()),
        ),
        (
            "Best patch F1-change",
            int(eligible["patch_f1_change"].idxmax()),
        ),
        (
            "Median patch F1-change",
            int(
                (
                    eligible["patch_f1_change"]
                    - eligible["patch_f1_change"].median()
                ).abs().idxmin()
            ),
        ),
        (
            "Lowest patch F1-change",
            int(eligible["patch_f1_change"].idxmin()),
        ),
    ]

    selected = []
    used = set()

    for reason, dataframe_index in candidates:
        row = metrics_df.loc[dataframe_index]
        index = int(row["index"])
        if index not in used:
            selected.append((reason, index))
            used.add(index)

    for _, row in eligible.sort_values(
        "gt_change_pixels",
        ascending=False,
    ).iterrows():
        if len(selected) >= 6:
            break
        index = int(row["index"])
        if index not in used:
            selected.append(("High change support", index))
            used.add(index)

    selected_payload = []

    for reason, index in selected:
        row = metrics_df.loc[
            metrics_df["index"] == index
        ].iloc[0]
        patch_id = row["patch_id"]
        gt, pred_masked = pred_cache[index]

        a, invalid_a, _ = read_reflectance(
            data_root / "test" / "A" / f"{patch_id}.tif"
        )
        b, invalid_b, _ = read_reflectance(
            data_root / "test" / "B" / f"{patch_id}.tif"
        )
        rgb_a, rgb_b = pair_false_color_nrg(
            a,
            b,
            invalid_a,
            invalid_b,
        )

        save_panel(
            representative_dir / f"{index:03d}_{patch_id}.png",
            patch_id,
            reason,
            rgb_a,
            rgb_b,
            gt,
            pred_masked,
            float(row["patch_f1_change"]),
        )

        selected_payload.append({
            "reason": reason,
            "index": index,
            "patch_id": patch_id,
            "f1": float(row["patch_f1_change"]),
            "rgb_a": rgb_a,
            "rgb_b": rgb_b,
            "gt": gt,
            "pred": pred_masked,
        })

    nrows = len(selected_payload)
    fig, axes = plt.subplots(
        nrows,
        4,
        figsize=(15.5, 3.2 * nrows),
        squeeze=False,
    )

    column_titles = [
        "A: NIR–Red–Green",
        "B: NIR–Red–Green",
        "Reference pseudo-label",
        "Refined SNUNet-CD prediction",
    ]

    for row_index, payload in enumerate(selected_payload):
        images = [
            payload["rgb_a"],
            payload["rgb_b"],
            mask_to_color(payload["gt"]),
            mask_to_color(payload["pred"]),
        ]

        for col_index, image in enumerate(images):
            ax = axes[row_index, col_index]
            ax.imshow(image)
            ax.axis("off")
            if row_index == 0:
                ax.set_title(
                    column_titles[col_index],
                    fontsize=12,
                    pad=8,
                )

        axes[row_index, 0].set_ylabel(
            f'{payload["reason"]}\n'
            f'{payload["patch_id"]}\n'
            f'F1-change = {payload["f1"]:.3f}',
            rotation=0,
            ha="right",
            va="center",
            labelpad=92,
            fontsize=9,
        )

    fig.suptitle(
        "Refined SNUNet-CD Qualitative Results on Representative Test Patches",
        fontsize=15,
        y=0.995,
    )
    fig.legend(
        handles=LEGEND_HANDLES,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.002),
    )
    fig.subplots_adjust(
        left=0.18,
        right=0.995,
        top=0.965,
        bottom=0.04,
        hspace=0.06,
        wspace=0.04,
    )
    fig.savefig(
        output_dir / "representative_contact_sheet.png",
        dpi=260,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        output_dir / "representative_contact_sheet.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print("[PASS] Refined qualitative export completed.")
    print("Output:", output_dir)


if __name__ == "__main__":
    main()
