# -*- coding: utf-8 -*-
"""Directional riverbank change metrics for Open-CD/MMEngine."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from mmengine.evaluator import BaseMetric

from opencd.registry import METRICS


@METRICS.register_module()
class RiverBankChangeMetric(BaseMetric):
    """Three-class confusion-matrix metrics plus binary change F1.

    Class order: 0 stable, 1 erosion, 2 deposition. Label 255 is ignored.
    """

    default_prefix = "rb"

    def __init__(self, ignore_index: int = 255, collect_device: str = "cpu", prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = int(ignore_index)

    def process(self, data_batch: dict, data_samples: List[dict]) -> None:
        for sample in data_samples:
            prediction = sample.pred_sem_seg.data.squeeze().detach().to("cpu").long()
            target = sample.gt_sem_seg.data.squeeze().detach().to("cpu").long()
            valid = target != self.ignore_index
            target = target[valid]
            prediction = prediction[valid]
            if target.numel() == 0:
                matrix = torch.zeros((3, 3), dtype=torch.int64)
            else:
                encoded = target * 3 + prediction.clamp(0, 2)
                matrix = torch.bincount(encoded, minlength=9).reshape(3, 3)
            self.results.append(matrix)

    @staticmethod
    def _safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator != 0,
        )

    def compute_metrics(self, results: List[torch.Tensor]) -> Dict[str, float]:
        matrix = torch.stack(results).sum(dim=0).numpy().astype(np.float64)
        tp = np.diag(matrix)
        gt = matrix.sum(axis=1)
        pred = matrix.sum(axis=0)
        precision = self._safe_div(tp, pred)
        recall = self._safe_div(tp, gt)
        f1 = self._safe_div(2 * precision * recall, precision + recall)
        iou = self._safe_div(tp, gt + pred - tp)
        oa = float(tp.sum() / matrix.sum()) if matrix.sum() else 0.0

        # Binary change: classes 1 and 2 are pooled as change.
        change_tp = matrix[1:, 1:].sum()
        change_fn = matrix[1:, 0].sum()
        change_fp = matrix[0, 1:].sum()
        change_precision = change_tp / (change_tp + change_fp) if change_tp + change_fp else 0.0
        change_recall = change_tp / (change_tp + change_fn) if change_tp + change_fn else 0.0
        change_f1 = (
            2 * change_precision * change_recall / (change_precision + change_recall)
            if change_precision + change_recall
            else 0.0
        )

        return {
            "OA": oa,
            "IoU_stable": float(iou[0]),
            "IoU_erosion": float(iou[1]),
            "IoU_deposition": float(iou[2]),
            "F1_stable": float(f1[0]),
            "F1_erosion": float(f1[1]),
            "F1_deposition": float(f1[2]),
            "F1_macro": float(f1.mean()),
            "F1_directional_macro": float(f1[1:].mean()),
            "mIoU": float(iou.mean()),
            "Precision_change": float(change_precision),
            "Recall_change": float(change_recall),
            "F1_change": float(change_f1),
            "support_stable": float(gt[0]),
            "support_erosion": float(gt[1]),
            "support_deposition": float(gt[2]),
        }
