
# -*- coding: utf-8 -*-
"""V3 extensions for directional riverbank change detection."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.transforms import BaseTransform
from mmengine.evaluator import BaseMetric

from opencd.registry import METRICS, MODELS, TRANSFORMS


@TRANSFORMS.register_module()
class RandomTemporalSwapPair(BaseTransform):
    """Swap A/B and simultaneously swap erosion/deposition labels.

    Original:
        0 = stable
        1 = erosion: land -> water
        2 = deposition: water -> land
        255 = ignore

    After swapping A and B:
        erosion <-> deposition
    """

    def __init__(self, prob: float = 0.5) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be in [0, 1]")
        self.prob = float(prob)

    def transform(self, results: dict) -> dict:
        if np.random.rand() >= self.prob:
            results["temporal_swapped"] = False
            return results

        images = results.get("img")
        if images is None or len(images) != 2:
            raise ValueError("RandomTemporalSwapPair expects exactly two images.")

        results["img"] = [images[1], images[0]]

        for key in results.get("seg_fields", []):
            label = results[key]
            source = label.copy()
            swapped = label.copy()

            swapped[source == 1] = 2
            swapped[source == 2] = 1

            results[key] = swapped

        results["temporal_swapped"] = True
        return results


@MODELS.register_module()
class RiverBankHierarchicalLoss(nn.Module):
    """Composite loss for stable/erosion/deposition segmentation.

    Components:
      1. Multiclass focal loss.
      2. Binary change Tversky loss: stable vs erosion+deposition.
      3. Direction loss calculated only on change pixels.
    """

    def __init__(
        self,
        focal_weight: float = 0.35,
        tversky_weight: float = 0.40,
        direction_weight: float = 0.25,
        focal_gamma: float = 2.0,
        focal_alpha=(0.10, 1.0, 1.0),
        tversky_alpha: float = 0.30,
        tversky_beta: float = 0.70,
        smooth: float = 1.0,
        loss_name: str = "loss_riverbank_hierarchical",
    ) -> None:
        super().__init__()

        if len(focal_alpha) != 3:
            raise ValueError("focal_alpha must contain three values.")

        self.focal_weight = float(focal_weight)
        self.tversky_weight = float(tversky_weight)
        self.direction_weight = float(direction_weight)

        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.smooth = float(smooth)
        self._loss_name = str(loss_name)

        self.register_buffer(
            "focal_alpha",
            torch.tensor(focal_alpha, dtype=torch.float32),
            persistent=False,
        )

    @property
    def loss_name(self) -> str:
        return self._loss_name

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight=None,
        avg_factor=None,
        reduction_override=None,
        ignore_index: int = 255,
        **kwargs,
    ) -> torch.Tensor:
        if pred.ndim != 4 or pred.shape[1] != 3:
            raise ValueError(
                f"Expected logits N×3×H×W, received {tuple(pred.shape)}"
            )

        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)

        target = target.long()
        valid = target != int(ignore_index)

        if not torch.any(valid):
            return pred.sum() * 0.0

        safe_target = target.clone()
        safe_target[~valid] = 0

        probabilities = torch.softmax(pred, dim=1)

        # --------------------------------------------------
        # 1. Multiclass focal loss
        # --------------------------------------------------
        ce_map = F.cross_entropy(
            pred,
            safe_target,
            reduction="none",
        )

        p_target = probabilities.gather(
            1,
            safe_target.unsqueeze(1),
        ).squeeze(1)

        p_target = p_target.clamp(min=1e-6, max=1.0)

        alpha = self.focal_alpha.to(
            device=pred.device,
            dtype=pred.dtype,
        )

        alpha_map = alpha[safe_target]

        focal_map = (
            alpha_map
            * torch.pow(1.0 - p_target, self.focal_gamma)
            * ce_map
        )

        focal_loss = focal_map[valid].mean()

        # --------------------------------------------------
        # 2. Binary change Tversky loss
        # --------------------------------------------------
        probability_change = probabilities[:, 1] + probabilities[:, 2]
        target_change = (safe_target > 0).to(dtype=pred.dtype)

        probability_change = probability_change[valid]
        target_change = target_change[valid]

        true_positive = torch.sum(
            probability_change * target_change
        )
        false_positive = torch.sum(
            probability_change * (1.0 - target_change)
        )
        false_negative = torch.sum(
            (1.0 - probability_change) * target_change
        )

        tversky_score = (
            true_positive + self.smooth
        ) / (
            true_positive
            + self.tversky_alpha * false_positive
            + self.tversky_beta * false_negative
            + self.smooth
        )

        tversky_loss = 1.0 - tversky_score

        # --------------------------------------------------
        # 3. Erosion/deposition direction loss
        # --------------------------------------------------
        change_mask = valid & (safe_target > 0)

        if torch.any(change_mask):
            direction_logits = (
                pred[:, 1:3]
                .permute(0, 2, 3, 1)
                [change_mask]
            )

            # erosion 1 -> direction class 0
            # deposition 2 -> direction class 1
            direction_target = safe_target[change_mask] - 1

            direction_loss = F.cross_entropy(
                direction_logits,
                direction_target,
                reduction="mean",
            )
        else:
            direction_loss = pred.sum() * 0.0

        total_loss = (
            self.focal_weight * focal_loss
            + self.tversky_weight * tversky_loss
            + self.direction_weight * direction_loss
        )

        return total_loss


@METRICS.register_module()
class RiverBankSelectionMetric(BaseMetric):
    """Metrics for three directional classes and checkpoint selection."""

    default_prefix = "rb"

    def __init__(
        self,
        ignore_index: int = 255,
        collect_device: str = "cpu",
        prefix=None,
    ) -> None:
        super().__init__(
            collect_device=collect_device,
            prefix=prefix,
        )
        self.ignore_index = int(ignore_index)


    def process(self, data_batch: dict, data_samples: List[dict]) -> None:
        """Accumulate a 3x3 confusion matrix for every validation sample.

        MMEngine Evaluator converts BaseDataElement outputs to dictionaries
        before invoking metric.process(). This implementation supports both
        dictionary and object forms for robustness.
        """
        for sample in data_samples:

            # MMEngine Evaluator normally supplies dictionaries.
            if isinstance(sample, dict):
                if "pred_sem_seg" not in sample:
                    raise KeyError(
                        "Validation sample does not contain pred_sem_seg. "
                        f"Available keys: {list(sample.keys())}"
                    )

                if "gt_sem_seg" not in sample:
                    raise KeyError(
                        "Validation sample does not contain gt_sem_seg. "
                        f"Available keys: {list(sample.keys())}"
                    )

                pred_field = sample["pred_sem_seg"]
                gt_field = sample["gt_sem_seg"]

                prediction = (
                    pred_field["data"]
                    if isinstance(pred_field, dict)
                    else pred_field.data
                )

                target = (
                    gt_field["data"]
                    if isinstance(gt_field, dict)
                    else gt_field.data
                )

            # Fallback for direct/offline use with SegDataSample objects.
            else:
                prediction = sample.pred_sem_seg.data
                target = sample.gt_sem_seg.data

            prediction = (
                prediction
                .squeeze()
                .detach()
                .to("cpu")
                .long()
            )

            target = (
                target
                .squeeze()
                .detach()
                .to("cpu")
                .long()
            )

            if prediction.shape != target.shape:
                raise ValueError(
                    "Prediction and target shapes are different: "
                    f"{tuple(prediction.shape)} != {tuple(target.shape)}"
                )

            valid = target != self.ignore_index
            target_valid = target[valid]
            prediction_valid = prediction[valid]

            if target_valid.numel() == 0:
                matrix = torch.zeros(
                    (3, 3),
                    dtype=torch.int64,
                )
            else:
                # row = ground truth, column = prediction
                encoded = (
                    target_valid * 3
                    + prediction_valid.clamp(0, 2)
                )

                matrix = torch.bincount(
                    encoded,
                    minlength=9,
                ).reshape(3, 3)

            self.results.append(matrix)

    @staticmethod
    def _safe_div(
        numerator: np.ndarray,
        denominator: np.ndarray,
    ) -> np.ndarray:
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator != 0,
        )

    def compute_metrics(
        self,
        results: List[torch.Tensor],
    ) -> Dict[str, float]:
        matrix = (
            torch.stack(results)
            .sum(dim=0)
            .numpy()
            .astype(np.float64)
        )

        tp = np.diag(matrix)
        gt = matrix.sum(axis=1)
        pred = matrix.sum(axis=0)

        precision = self._safe_div(tp, pred)
        recall = self._safe_div(tp, gt)
        f1 = self._safe_div(
            2.0 * precision * recall,
            precision + recall,
        )

        iou = self._safe_div(
            tp,
            gt + pred - tp,
        )

        oa = (
            float(tp.sum() / matrix.sum())
            if matrix.sum()
            else 0.0
        )

        # Binary change: erosion and deposition are pooled.
        change_tp = matrix[1:, 1:].sum()
        change_fn = matrix[1:, 0].sum()
        change_fp = matrix[0, 1:].sum()

        change_precision = (
            change_tp / (change_tp + change_fp)
            if change_tp + change_fp
            else 0.0
        )

        change_recall = (
            change_tp / (change_tp + change_fn)
            if change_tp + change_fn
            else 0.0
        )

        change_f1 = (
            2.0 * change_precision * change_recall
            / (change_precision + change_recall)
            if change_precision + change_recall
            else 0.0
        )

        erosion_f1 = float(f1[1])
        deposition_f1 = float(f1[2])

        directional_macro = (
            erosion_f1 + deposition_f1
        ) / 2.0

        directional_hmean = (
            2.0 * erosion_f1 * deposition_f1
            / (erosion_f1 + deposition_f1)
            if erosion_f1 + deposition_f1
            else 0.0
        )

        # Checkpoint must perform well at both:
        # - detecting change;
        # - distinguishing erosion/deposition.
        selection_score = (
            0.50 * float(change_f1)
            + 0.50 * directional_hmean
        )

        return {
            "OA": oa,
            "IoU_stable": float(iou[0]),
            "IoU_erosion": float(iou[1]),
            "IoU_deposition": float(iou[2]),
            "F1_stable": float(f1[0]),
            "F1_erosion": erosion_f1,
            "F1_deposition": deposition_f1,
            "F1_macro": float(f1.mean()),
            "F1_directional_macro": directional_macro,
            "F1_directional_hmean": directional_hmean,
            "F1_change": float(change_f1),
            "Precision_change": float(change_precision),
            "Recall_change": float(change_recall),
            "Score_selection": selection_score,
            "support_stable": float(gt[0]),
            "support_erosion": float(gt[1]),
            "support_deposition": float(gt[2]),
        }
