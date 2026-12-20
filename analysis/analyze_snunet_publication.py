from __future__ import annotations

import json
import shutil
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    label as connected_components,
)

from mmengine import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint

import opencd
import riverbank_opencd

from opencd.registry import DATASETS, MODELS


ROOT = Path(os.environ["RB_RELEASE_ROOT"])

DATA_ROOT = Path(os.environ["RB_DATA_ROOT"])

RELEASE_ROOT = (
    ROOT / "SNUNET_V3B_FULL100_RELEASE"
)

OUTPUT_ROOT = Path(os.environ["RB_OUTPUT_ROOT"])

if OUTPUT_ROOT.exists():
    raise FileExistsError(OUTPUT_ROOT)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 1. TÌM CONFIG VÀ CHECKPOINT
# ============================================================

config_matches = list(
    RELEASE_ROOT.rglob(
        "snunet_v3b_precision_balanced.py"
    )
)

assert config_matches, (
    "Không tìm thấy config SNUNet."
)

CONFIG_PATH = sorted(
    config_matches,
    key=lambda path: (
        len(path.parts),
        str(path),
    ),
)[0]

checkpoint_matches = list(
    RELEASE_ROOT.rglob(
        "best_rb_Score_selection_epoch_47.pth"
    )
)

assert checkpoint_matches, (
    "Không tìm thấy checkpoint SNUNet."
)

assert len(checkpoint_matches)==1, checkpoint_matches
CHECKPOINT_PATH = checkpoint_matches[0]

print("Config:")
print(CONFIG_PATH)

print("\nCheckpoint:")
print(CHECKPOINT_PATH)


# ============================================================
# 2. BUILD MODEL VÀ DATASET
# ============================================================

cfg = Config.fromfile(
    str(CONFIG_PATH)
)

cfg.test_dataloader.dataset.data_root = (
    str(DATA_ROOT)
)

cfg.test_dataloader.dataset.ann_file = (
    "splits/test.txt"
)

init_default_scope("opencd")

model = MODELS.build(
    cfg.model
)

load_checkpoint(
    model,
    str(CHECKPOINT_PATH),
    map_location="cpu", strict=True,
)

device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)

model.to(device)
model.eval()

dataset = DATASETS.build(
    cfg.test_dataloader.dataset
)

split_ids = [
    line.strip()
    for line in (
        DATA_ROOT
        / "splits"
        / "test.txt"
    ).read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(split_ids) == len(dataset)

print("\nDataset entries:", len(dataset))
print("Device:", device)


# ============================================================
# 3. HÀM HỖ TRỢ
# ============================================================

def extract_logits(
    inputs,
    data_samples,
):
    metadata = [
        sample.metainfo
        for sample in data_samples
    ]

    logits = model.encode_decode(
        inputs,
        metadata,
    )

    if isinstance(logits, (list, tuple)):
        logits = logits[0]

    if isinstance(logits, dict):
        tensors = [
            value
            for value in logits.values()
            if torch.is_tensor(value)
        ]

        assert tensors
        logits = tensors[0]

    return logits


def get_ground_truth(data_sample):
    return (
        data_sample
        .gt_sem_seg
        .data
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )


def f1_binary(
    ground_truth,
    prediction,
    valid_mask,
):
    gt = ground_truth[valid_mask]
    pred = prediction[valid_mask]

    tp = np.sum((gt == 1) & (pred == 1))
    fp = np.sum((gt == 0) & (pred == 1))
    fn = np.sum((gt == 1) & (pred == 0))

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)

    return (
        2
        * precision
        * recall
        / (precision + recall + 1e-12)
    )


def class_f1(
    gt,
    pred,
    class_value,
    valid,
):
    gt_class = (
        gt[valid] == class_value
    )

    pred_class = (
        pred[valid] == class_value
    )

    tp = np.sum(gt_class & pred_class)
    fp = np.sum(~gt_class & pred_class)
    fn = np.sum(gt_class & ~pred_class)

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)

    return (
        2
        * precision
        * recall
        / (precision + recall + 1e-12)
    )


def make_boundary(mask):
    if not np.any(mask):
        return np.zeros_like(
            mask,
            dtype=bool,
        )

    return (
        mask
        ^ binary_erosion(mask)
    )


def false_color(array_chw):
    from inference import false_color_pair
    valid=np.isfinite(array_chw).all(axis=0)&~np.isclose(array_chw,-9999).any(axis=0)
    return false_color_pair(array_chw,array_chw,valid)[0]



def read_raster(
    sample_id,
    folder,
):
    path = (
        DATA_ROOT
        / "test"
        / folder
        / f"{sample_id}.tif"
    )

    with rasterio.open(path) as source:
        return source.read()


def color_mask(mask):
    result = np.ones(
        mask.shape + (3,),
        dtype=np.float32,
    )

    result[mask == 0] = (
        0.62,
        0.62,
        0.62,
    )

    result[mask == 1] = (
        0.90,
        0.12,
        0.12,
    )

    result[mask == 2] = (
        0.12,
        0.30,
        0.95,
    )

    result[mask == 255] = (
        1.0,
        1.0,
        1.0,
    )

    return result


def error_map(
    gt,
    pred,
):
    valid = gt != 255
    gt_change = gt != 0
    pred_change = pred != 0

    result = np.ones(
        gt.shape + (3,),
        dtype=np.float32,
    )

    tn = (
        valid
        & ~gt_change
        & ~pred_change
    )

    tp = (
        valid
        & gt_change
        & pred_change
    )

    fp = (
        valid
        & ~gt_change
        & pred_change
    )

    fn = (
        valid
        & gt_change
        & ~pred_change
    )

    result[tn] = (0.65, 0.65, 0.65)
    result[tp] = (0.10, 0.75, 0.25)
    result[fp] = (0.95, 0.10, 0.10)
    result[fn] = (1.00, 0.75, 0.05)
    result[~valid] = (1.0, 1.0, 1.0)

    return result


# ============================================================
# 4. BỘ NHỚ THỐNG KÊ
# ============================================================

confusion = np.zeros(
    (3, 3),
    dtype=np.int64,
)

thresholds = np.linspace(
    0.05,
    0.95,
    19,
)

tasks = [
    "change",
    "erosion",
    "deposition",
]

threshold_stats = {
    task: {
        "tp": np.zeros(
            len(thresholds),
            dtype=np.int64,
        ),
        "fp": np.zeros(
            len(thresholds),
            dtype=np.int64,
        ),
        "fn": np.zeros(
            len(thresholds),
            dtype=np.int64,
        ),
    }
    for task in tasks
}

calibration_bins = np.linspace(
    0,
    1,
    11,
)

calibration_count = np.zeros(
    10,
    dtype=np.int64,
)

calibration_confidence = np.zeros(
    10,
    dtype=np.float64,
)

calibration_accuracy = np.zeros(
    10,
    dtype=np.float64,
)

boundary_tolerances = [
    1,
    2,
    3,
    5,
    10,
]

boundary_stats = {
    tolerance: {
        "matched_prediction": 0,
        "prediction_boundary": 0,
        "matched_ground_truth": 0,
        "ground_truth_boundary": 0,
    }
    for tolerance in boundary_tolerances
}

object_records = []
patch_records = []
swap_records = []
band_records = []

# Chỉ chạy các sensitivity test tốn thời gian
# trên 24 patch trải đều toàn bộ tập test.
sensitivity_indices = set(
    np.linspace(
        0,
        len(dataset) - 1,
        min(24, len(dataset)),
        dtype=int,
    ).tolist()
)


# ============================================================
# 5. INFERENCE TOÀN BỘ TẬP TEST
# ============================================================

for index in range(len(dataset)):
    sample_id = split_ids[index]

    batch = pseudo_collate([
        dataset[index]
    ])

    processed = model.data_preprocessor(
        batch,
        training=False,
    )

    inputs = processed[
        "inputs"
    ].to(device)

    data_samples = processed[
        "data_samples"
    ]

    with torch.no_grad():
        logits = extract_logits(
            inputs,
            data_samples,
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )[0]
            .detach()
            .cpu()
            .numpy()
        )

    prediction = (
        probabilities
        .argmax(axis=0)
        .astype(np.uint8)
    )

    ground_truth = get_ground_truth(
        data_samples[0]
    )

    valid = ground_truth != 255

    gt_valid = ground_truth[valid]
    pred_valid = prediction[valid]

    # Confusion matrix.
    for gt_class in range(3):
        for pred_class in range(3):
            confusion[
                gt_class,
                pred_class,
            ] += np.sum(
                (gt_valid == gt_class)
                & (pred_valid == pred_class)
            )

    period = (
        "2024-2025"
        if "2024_2025" in sample_id
        else "2025-2026"
    )

    gt_change = (
        ground_truth != 0
    ).astype(np.uint8)

    pred_change = (
        prediction != 0
    ).astype(np.uint8)

    patch_f1_change = f1_binary(
        gt_change,
        pred_change,
        valid,
    )

    patch_records.append({
        "sample_id": sample_id,
        "period": period,
        "F1_change": patch_f1_change,
        "F1_erosion": class_f1(
            ground_truth,
            prediction,
            1,
            valid,
        ),
        "F1_deposition": class_f1(
            ground_truth,
            prediction,
            2,
            valid,
        ),
        "erosion_pixels": int(
            np.sum(ground_truth == 1)
        ),
        "deposition_pixels": int(
            np.sum(ground_truth == 2)
        ),
    })

    # Threshold curves.
    score_values = {
        "change": (
            1.0 - probabilities[0]
        )[valid],
        "erosion": (
            probabilities[1]
        )[valid],
        "deposition": (
            probabilities[2]
        )[valid],
    }

    truth_values = {
        "change": (
            ground_truth[valid] != 0
        ),
        "erosion": (
            ground_truth[valid] == 1
        ),
        "deposition": (
            ground_truth[valid] == 2
        ),
    }

    for task_name in tasks:
        score = score_values[task_name]
        truth = truth_values[task_name]

        predicted_matrix = (
            score[None, :]
            >= thresholds[:, None]
        )

        threshold_stats[
            task_name
        ]["tp"] += np.sum(
            predicted_matrix
            & truth[None, :],
            axis=1,
        )

        threshold_stats[
            task_name
        ]["fp"] += np.sum(
            predicted_matrix
            & ~truth[None, :],
            axis=1,
        )

        threshold_stats[
            task_name
        ]["fn"] += np.sum(
            ~predicted_matrix
            & truth[None, :],
            axis=1,
        )

    # Calibration.
    confidence = (
        probabilities.max(axis=0)
    )[valid]

    correctness = (
        prediction == ground_truth
    )[valid]

    bin_indices = np.clip(
        np.digitize(
            confidence,
            calibration_bins,
        ) - 1,
        0,
        9,
    )

    for bin_index in range(10):
        selected = (
            bin_indices == bin_index
        )

        count = np.sum(selected)

        if count == 0:
            continue

        calibration_count[
            bin_index
        ] += count

        calibration_confidence[
            bin_index
        ] += confidence[
            selected
        ].sum()

        calibration_accuracy[
            bin_index
        ] += correctness[
            selected
        ].sum()

    # Boundary F1 cho binary change.
    gt_boundary = make_boundary(
        (ground_truth != 0) & valid
    )

    pred_boundary = make_boundary(
        (prediction != 0) & valid
    )

    if np.any(gt_boundary):
        distance_to_gt = (
            distance_transform_edt(
                ~gt_boundary
            )
        )
    else:
        distance_to_gt = np.full(
            gt_boundary.shape,
            np.inf,
        )

    if np.any(pred_boundary):
        distance_to_prediction = (
            distance_transform_edt(
                ~pred_boundary
            )
        )
    else:
        distance_to_prediction = np.full(
            pred_boundary.shape,
            np.inf,
        )

    for tolerance in boundary_tolerances:
        boundary_stats[
            tolerance
        ]["matched_prediction"] += int(
            np.sum(
                pred_boundary
                & (
                    distance_to_gt
                    <= tolerance
                )
            )
        )

        boundary_stats[
            tolerance
        ]["prediction_boundary"] += int(
            pred_boundary.sum()
        )

        boundary_stats[
            tolerance
        ]["matched_ground_truth"] += int(
            np.sum(
                gt_boundary
                & (
                    distance_to_prediction
                    <= tolerance
                )
            )
        )

        boundary_stats[
            tolerance
        ]["ground_truth_boundary"] += int(
            gt_boundary.sum()
        )

    # Phân tích connected components.
    for class_value, class_name in [
        (1, "erosion"),
        (2, "deposition"),
    ]:
        component_map, component_count = (
            connected_components(
                ground_truth == class_value
            )
        )

        for component_id in range(
            1,
            component_count + 1,
        ):
            component = (
                component_map == component_id
            )

            size = int(component.sum())

            if size <= 20:
                size_group = "small_1_20"

            elif size <= 100:
                size_group = "medium_21_100"

            elif size <= 500:
                size_group = "large_101_500"

            else:
                size_group = "very_large_gt500"

            overlap_recall = float(
                np.mean(
                    prediction[
                        component
                    ] == class_value
                )
            )

            object_records.append({
                "sample_id": sample_id,
                "period": period,
                "class": class_name,
                "size_pixels": size,
                "size_group": size_group,
                "component_recall": (
                    overlap_recall
                ),
                "detected_at_50_percent": (
                    overlap_recall >= 0.5
                ),
            })

    # Sensitivity tests.
    if index in sensitivity_indices:
        # Temporal swap:
        # A/B đổi chỗ; sau đó đổi ngược
        # erosion và deposition trong prediction.
        swapped_inputs = torch.cat(
            [
                inputs[:, 5:10],
                inputs[:, 0:5],
            ],
            dim=1,
        )

        with torch.no_grad():
            swapped_logits = extract_logits(
                swapped_inputs,
                data_samples,
            )

            swapped_prediction = (
                swapped_logits
                .argmax(dim=1)[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

        restored_swap = (
            swapped_prediction.copy()
        )

        restored_swap[
            swapped_prediction == 1
        ] = 2

        restored_swap[
            swapped_prediction == 2
        ] = 1

        swap_records.append({
            "sample_id": sample_id,
            "period": period,
            "pixel_agreement": float(
                np.mean(
                    restored_swap[valid]
                    == prediction[valid]
                )
            ),
            "directional_agreement_on_change": float(
                np.mean(
                    restored_swap[
                        valid
                        & (
                            prediction != 0
                        )
                    ]
                    == prediction[
                        valid
                        & (
                            prediction != 0
                        )
                    ]
                )
            ) if np.any(
                valid
                & (
                    prediction != 0
                )
            ) else np.nan,
        })

        # Band occlusion.
        band_names = [
            "Blue",
            "Green",
            "Red",
            "NIR",
            "SWIR",
        ]

        for band_index, band_name in enumerate(
            band_names
        ):
            occluded_inputs = (
                inputs.clone()
            )

            # Input đã normalize,
            # nên 0 tương ứng gần mean.
            occluded_inputs[
                :, band_index
            ] = 0

            occluded_inputs[
                :, band_index + 5
            ] = 0

            with torch.no_grad():
                occluded_logits = (
                    extract_logits(
                        occluded_inputs,
                        data_samples,
                    )
                )

                occluded_prediction = (
                    occluded_logits
                    .argmax(dim=1)[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.uint8)
                )

            occluded_change = (
                occluded_prediction != 0
            ).astype(np.uint8)

            occluded_f1 = f1_binary(
                gt_change,
                occluded_change,
                valid,
            )

            band_records.append({
                "sample_id": sample_id,
                "period": period,
                "band": band_name,
                "original_F1_change": (
                    patch_f1_change
                ),
                "occluded_F1_change": (
                    occluded_f1
                ),
                "F1_drop": (
                    patch_f1_change
                    - occluded_f1
                ),
            })

    if (
        (index + 1) % 25 == 0
        or index + 1 == len(dataset)
    ):
        print(
            f"Processed "
            f"{index + 1}/{len(dataset)}"
        )


# ============================================================
# 6. LƯU BẢNG DỮ LIỆU
# ============================================================

patch_df = pd.DataFrame(
    patch_records
)

object_df = pd.DataFrame(
    object_records
)

swap_df = pd.DataFrame(
    swap_records
)

band_df = pd.DataFrame(
    band_records
)

patch_df.to_csv(
    OUTPUT_ROOT
    / "patch_level_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)

object_df.to_csv(
    OUTPUT_ROOT
    / "object_size_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)

swap_df.to_csv(
    OUTPUT_ROOT
    / "temporal_swap_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)

band_df.to_csv(
    OUTPUT_ROOT
    / "band_occlusion_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 7. CONFUSION MATRIX
# ============================================================

class_names = [
    "Stable",
    "Erosion",
    "Deposition",
]

fig, axis = plt.subplots(
    figsize=(6, 5)
)

image = axis.imshow(
    confusion
)

axis.set_xticks(range(3))
axis.set_yticks(range(3))
axis.set_xticklabels(class_names)
axis.set_yticklabels(class_names)

axis.set_xlabel("Predicted")
axis.set_ylabel("Reference pseudo-label")

axis.set_title(
    "SNUNet-CD confusion matrix"
)

for row in range(3):
    for column in range(3):
        axis.text(
            column,
            row,
            f"{confusion[row, column]:,}",
            ha="center",
            va="center",
            fontsize=9,
        )

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "01_confusion_counts.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

row_sums = (
    confusion.sum(
        axis=1,
        keepdims=True,
    )
    + 1e-12
)

confusion_normalized = (
    confusion / row_sums
)

fig, axis = plt.subplots(
    figsize=(6, 5)
)

image = axis.imshow(
    confusion_normalized,
    vmin=0,
    vmax=1,
)

axis.set_xticks(range(3))
axis.set_yticks(range(3))
axis.set_xticklabels(class_names)
axis.set_yticklabels(class_names)

axis.set_xlabel("Predicted")
axis.set_ylabel("Reference pseudo-label")

axis.set_title(
    "SNUNet-CD row-normalized confusion matrix"
)

for row in range(3):
    for column in range(3):
        axis.text(
            column,
            row,
            f"{confusion_normalized[row, column]:.3f}",
            ha="center",
            va="center",
        )

plt.colorbar(
    image,
    ax=axis,
    label="Proportion",
)

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "02_confusion_normalized.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 8. PR CURVE VÀ F1 THEO THRESHOLD
# ============================================================

threshold_rows = []

fig_pr, axis_pr = plt.subplots(
    figsize=(7, 6)
)

fig_f1, axis_f1 = plt.subplots(
    figsize=(7, 6)
)

for task_name in tasks:
    tp = threshold_stats[
        task_name
    ]["tp"]

    fp = threshold_stats[
        task_name
    ]["fp"]

    fn = threshold_stats[
        task_name
    ]["fn"]

    precision = (
        tp / (tp + fp + 1e-12)
    )

    recall = (
        tp / (tp + fn + 1e-12)
    )

    f1_values = (
        2
        * precision
        * recall
        / (
            precision
            + recall
            + 1e-12
        )
    )

    axis_pr.plot(
        recall,
        precision,
        marker="o",
        label=task_name,
    )

    axis_f1.plot(
        thresholds,
        f1_values,
        marker="o",
        label=task_name,
    )

    for index, threshold in enumerate(
        thresholds
    ):
        threshold_rows.append({
            "task": task_name,
            "threshold": threshold,
            "precision": (
                precision[index]
            ),
            "recall": recall[index],
            "F1": f1_values[index],
        })

axis_pr.set_xlabel("Recall")
axis_pr.set_ylabel("Precision")
axis_pr.set_xlim(0, 1)
axis_pr.set_ylim(0, 1)
axis_pr.grid(True, alpha=0.3)
axis_pr.legend()

axis_pr.set_title(
    "SNUNet-CD precision-recall curves"
)

fig_pr.tight_layout()
fig_pr.savefig(
    OUTPUT_ROOT
    / "03_precision_recall_curves.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig_pr)

axis_f1.set_xlabel(
    "Probability threshold"
)

axis_f1.set_ylabel("F1 score")
axis_f1.set_xlim(0, 1)
axis_f1.set_ylim(0, 1)
axis_f1.grid(True, alpha=0.3)
axis_f1.legend()

axis_f1.set_title(
    "SNUNet-CD threshold sensitivity"
)

fig_f1.tight_layout()
fig_f1.savefig(
    OUTPUT_ROOT
    / "04_threshold_sensitivity.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig_f1)

pd.DataFrame(
    threshold_rows
).to_csv(
    OUTPUT_ROOT
    / "threshold_curves.csv",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 9. CALIBRATION CURVE
# ============================================================

nonempty = calibration_count > 0

mean_confidence = (
    calibration_confidence[nonempty]
    / calibration_count[nonempty]
)

mean_accuracy = (
    calibration_accuracy[nonempty]
    / calibration_count[nonempty]
)

fig, axis = plt.subplots(
    figsize=(6, 6)
)

axis.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration",
)

axis.plot(
    mean_confidence,
    mean_accuracy,
    marker="o",
    label="SNUNet-CD",
)

axis.set_xlim(0, 1)
axis.set_ylim(0, 1)

axis.set_xlabel(
    "Mean confidence"
)

axis.set_ylabel(
    "Empirical accuracy"
)

axis.set_title(
    "SNUNet-CD calibration curve"
)

axis.grid(True, alpha=0.3)
axis.legend()

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "05_calibration_curve.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 10. PATCH-LEVEL DISTRIBUTION
# ============================================================

period_order = [
    "2024-2025",
    "2025-2026",
]

metric_names = [
    "F1_change",
    "F1_erosion",
    "F1_deposition",
]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14, 5),
)

for axis, metric_name in zip(
    axes,
    metric_names,
):
    values = [
        patch_df.loc[
            patch_df["period"] == period,
            metric_name,
        ].to_numpy()
        for period in period_order
    ]

    axis.boxplot(
        values,
        labels=period_order,
        showfliers=True,
    )

    axis.set_ylim(0, 1)
    axis.set_ylabel(metric_name)
    axis.grid(True, alpha=0.25)

fig.suptitle(
    "SNUNet-CD patch-level performance"
)

fig.tight_layout()
fig.savefig(
    OUTPUT_ROOT
    / "06_patch_metric_boxplots.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 11. BOUNDARY F1
# ============================================================

boundary_rows = []

for tolerance in boundary_tolerances:
    values = boundary_stats[
        tolerance
    ]

    precision = (
        values["matched_prediction"]
        / (
            values["prediction_boundary"]
            + 1e-12
        )
    )

    recall = (
        values["matched_ground_truth"]
        / (
            values["ground_truth_boundary"]
            + 1e-12
        )
    )

    f1_value = (
        2
        * precision
        * recall
        / (
            precision
            + recall
            + 1e-12
        )
    )

    boundary_rows.append({
        "tolerance_pixels": tolerance,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_F1": f1_value,
    })

boundary_df = pd.DataFrame(
    boundary_rows
)

boundary_df.to_csv(
    OUTPUT_ROOT
    / "boundary_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)

fig, axis = plt.subplots(
    figsize=(7, 5)
)

axis.plot(
    boundary_df["tolerance_pixels"],
    boundary_df["boundary_precision"],
    marker="o",
    label="Precision",
)

axis.plot(
    boundary_df["tolerance_pixels"],
    boundary_df["boundary_recall"],
    marker="o",
    label="Recall",
)

axis.plot(
    boundary_df["tolerance_pixels"],
    boundary_df["boundary_F1"],
    marker="o",
    label="F1",
)

axis.set_xlabel(
    "Boundary tolerance (pixels)"
)

axis.set_ylabel("Score")
axis.set_ylim(0, 1)
axis.grid(True, alpha=0.3)
axis.legend()

axis.set_title(
    "SNUNet-CD boundary accuracy"
)

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "07_boundary_f1.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 12. OBJECT-SIZE ANALYSIS
# ============================================================

object_summary = (
    object_df
    .groupby([
        "class",
        "size_group",
    ])
    .agg(
        component_count=(
            "component_recall",
            "size",
        ),
        mean_component_recall=(
            "component_recall",
            "mean",
        ),
        detection_rate=(
            "detected_at_50_percent",
            "mean",
        ),
    )
    .reset_index()
)

object_summary.to_csv(
    OUTPUT_ROOT
    / "object_size_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

size_order = [
    "small_1_20",
    "medium_21_100",
    "large_101_500",
    "very_large_gt500",
]

fig, axis = plt.subplots(
    figsize=(10, 5)
)

x = np.arange(
    len(size_order)
)

width = 0.36

for offset, class_name in [
    (-width / 2, "erosion"),
    (width / 2, "deposition"),
]:
    class_values = []

    for size_group in size_order:
        rows = object_summary[
            (
                object_summary["class"]
                == class_name
            )
            & (
                object_summary["size_group"]
                == size_group
            )
        ]

        class_values.append(
            rows["detection_rate"].iloc[0]
            if len(rows)
            else np.nan
        )

    axis.bar(
        x + offset,
        class_values,
        width=width,
        label=class_name,
    )

axis.set_xticks(x)

axis.set_xticklabels(
    [
        "1–20",
        "21–100",
        "101–500",
        ">500",
    ]
)

axis.set_xlabel(
    "Ground-truth component size (pixels)"
)

axis.set_ylabel(
    "Detection rate at ≥50% overlap"
)

axis.set_ylim(0, 1)
axis.legend()

axis.set_title(
    "SNUNet-CD detection by object size"
)

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "08_object_size_analysis.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 13. TEMPORAL SWAP
# ============================================================

fig, axis = plt.subplots(
    figsize=(7, 5)
)

swap_values = [
    swap_df["pixel_agreement"]
    .dropna()
    .to_numpy(),

    swap_df[
        "directional_agreement_on_change"
    ]
    .dropna()
    .to_numpy(),
]

axis.boxplot(
    swap_values,
    labels=[
        "All valid pixels",
        "Predicted change pixels",
    ],
)

axis.set_ylim(0, 1)

axis.set_ylabel(
    "A/B-swap consistency"
)

axis.set_title(
    "SNUNet-CD temporal-direction consistency"
)

axis.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "09_temporal_swap_consistency.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 14. BAND OCCLUSION
# ============================================================

band_summary = (
    band_df
    .groupby("band")
    .agg(
        mean_F1_drop=(
            "F1_drop",
            "mean",
        ),
        median_F1_drop=(
            "F1_drop",
            "median",
        ),
        standard_deviation=(
            "F1_drop",
            "std",
        ),
    )
    .reset_index()
)

band_order = [
    "Blue",
    "Green",
    "Red",
    "NIR",
    "SWIR",
]

band_summary[
    "order"
] = band_summary[
    "band"
].map({
    name: index
    for index, name in enumerate(
        band_order
    )
})

band_summary = band_summary.sort_values(
    "order"
)

band_summary.to_csv(
    OUTPUT_ROOT
    / "band_occlusion_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

fig, axis = plt.subplots(
    figsize=(8, 5)
)

axis.bar(
    band_summary["band"],
    band_summary["mean_F1_drop"],
    yerr=band_summary[
        "standard_deviation"
    ].fillna(0),
    capsize=4,
)

axis.axhline(
    0,
    linewidth=1,
)

axis.set_ylabel(
    "Mean decrease in patch F1 change"
)

axis.set_xlabel(
    "Occluded Sentinel-2 band"
)

axis.set_title(
    "SNUNet-CD band-occlusion sensitivity"
)

plt.tight_layout()
plt.savefig(
    OUTPUT_ROOT
    / "10_band_occlusion_sensitivity.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ============================================================
# 15. ERROR MAP EXAMPLES
# ============================================================

selected_rows = []

for period in period_order:
    period_df = (
        patch_df[
            patch_df["period"] == period
        ]
        .sort_values("F1_change")
        .reset_index(drop=True)
    )

    selected_rows.extend([
        (
            "difficult",
            period_df.iloc[0],
        ),
        (
            "median",
            period_df.iloc[
                len(period_df) // 2
            ],
        ),
        (
            "best",
            period_df.iloc[-1],
        ),
    ])

fig, axes = plt.subplots(
    len(selected_rows),
    7,
    figsize=(21, 3.2 * len(selected_rows)),
)

for row_index, (
    difficulty,
    row,
) in enumerate(selected_rows):
    sample_id = row["sample_id"]
    dataset_index = split_ids.index(
        sample_id
    )

    batch = pseudo_collate([
        dataset[dataset_index]
    ])

    processed = model.data_preprocessor(
        batch,
        training=False,
    )

    inputs = processed[
        "inputs"
    ].to(device)

    data_samples = processed[
        "data_samples"
    ]

    with torch.no_grad():
        logits = extract_logits(
            inputs,
            data_samples,
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )[0]
            .detach()
            .cpu()
            .numpy()
        )

    prediction = (
        probabilities
        .argmax(axis=0)
        .astype(np.uint8)
    )

    ground_truth = get_ground_truth(
        data_samples[0]
    )

    array_a = read_raster(
        sample_id,
        "A",
    )

    array_b = read_raster(
        sample_id,
        "B",
    )

    confidence = probabilities.max(
        axis=0
    )

    entropy = -np.sum(
        probabilities
        * np.log(
            probabilities + 1e-10
        ),
        axis=0,
    ) / np.log(3)

    images = [
        false_color(array_a),
        false_color(array_b),
        color_mask(ground_truth),
        color_mask(prediction),
        error_map(
            ground_truth,
            prediction,
        ),
        confidence,
        entropy,
    ]

    titles = [
        "A: NIR–R–G",
        "B: NIR–R–G",
        "Reference pseudo-label",
        "Prediction",
        "TP / FP / FN",
        "Confidence",
        "Entropy",
    ]

    for column_index, (
        image_value,
        title,
    ) in enumerate(
        zip(images, titles)
    ):
        axis = axes[
            row_index,
            column_index,
        ]

        if column_index >= 5:
            axis.imshow(
                image_value,
                vmin=0,
                vmax=1,
            )
        else:
            axis.imshow(
                image_value
            )

        axis.set_title(
            title,
            fontsize=9,
        )

        axis.axis("off")

    axes[row_index, 0].set_ylabel(
        f"{row['period']}\n"
        f"{difficulty}\n"
        f"F1={row['F1_change']:.3f}",
        fontsize=9,
    )

fig.suptitle(
    "SNUNet-CD qualitative error and uncertainty analysis",
    fontsize=14,
)

fig.tight_layout()

fig.savefig(
    OUTPUT_ROOT
    / "11_error_confidence_entropy_examples.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 16. SUMMARY VÀ ZIP
# ============================================================

summary = {
    "model": "SNUNet-CD",
    "checkpoint": str(
        CHECKPOINT_PATH
    ),
    "test_patches": len(dataset),
    "sensitivity_test_patches": (
        len(sensitivity_indices)
    ),
    "dataset_note": (
        "Analysis performed on the "
        "reconstructed 248-patch test set."
    ),
}

(
    OUTPUT_ROOT
    / "analysis_summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

archive = shutil.make_archive(
    str(OUTPUT_ROOT),
    "zip",
    root_dir=ROOT,
    base_dir=OUTPUT_ROOT.name,
)

print("\n[PASS] SNUNet analysis complete.")
print("Output:", OUTPUT_ROOT)
print("ZIP:", archive)
