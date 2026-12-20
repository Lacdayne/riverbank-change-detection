# -*- coding: utf-8 -*-
"""Rasterio-based Open-CD transforms for five-band GeoTIFF pairs."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import rasterio
from mmcv.transforms import BaseTransform

from opencd.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadMultiSpectralPairFromFile(BaseTransform):
    """Load two five-band GeoTIFFs as HWC float32 arrays.

    Invalid values and the file nodata value are replaced with per-band fill
    values, normally the train-only means. Therefore invalid image pixels become
    zero after normalization; their labels remain 255 and are excluded from loss.
    """

    def __init__(
        self,
        expected_bands: int = 5,
        fill_values: Optional[Sequence[float]] = None,
        strict_grid: bool = True,
    ) -> None:
        self.expected_bands = int(expected_bands)
        self.fill_values = (
            np.asarray(fill_values, dtype=np.float32)
            if fill_values is not None
            else np.zeros(self.expected_bands, dtype=np.float32)
        )
        if self.fill_values.shape != (self.expected_bands,):
            raise ValueError(
                f"fill_values must have shape ({self.expected_bands},), got {self.fill_values.shape}"
            )
        self.strict_grid = bool(strict_grid)

    @staticmethod
    def _signature(src) -> Tuple:
        return str(src.crs), tuple(src.transform), src.width, src.height

    def transform(self, results: dict) -> dict:
        paths = results["img_path"]
        if len(paths) != 2:
            raise ValueError(f"Expected two image paths, got {paths}")
        images = []
        signatures = []
        for path in paths:
            with rasterio.open(path) as src:
                if src.count != self.expected_bands:
                    raise ValueError(
                        f"{path}: expected {self.expected_bands} bands, found {src.count}"
                    )
                arr = src.read().astype(np.float32)
                invalid = ~np.isfinite(arr)
                if src.nodata is not None and np.isfinite(src.nodata):
                    invalid |= np.isclose(arr, src.nodata)
                for band in range(self.expected_bands):
                    arr[band][invalid[band]] = self.fill_values[band]
                images.append(np.moveaxis(arr, 0, -1))
                signatures.append(self._signature(src))
        if self.strict_grid and signatures[0] != signatures[1]:
            raise ValueError(f"A/B grid mismatch: {signatures[0]} != {signatures[1]}")
        results["img"] = images
        results["img_shape"] = images[0].shape[:2]
        results["ori_shape"] = images[0].shape[:2]
        return results


@TRANSFORMS.register_module()
class LoadRiverBankAnnotations(BaseTransform):
    """Load one-band uint8 labels with values 0, 1, 2 and 255."""

    def __init__(self, valid_values=(0, 1, 2, 255)) -> None:
        self.valid_values = set(map(int, valid_values))

    def transform(self, results: dict) -> dict:
        path = results["seg_map_path"]
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"{path}: expected one label band, found {src.count}")
            label = src.read(1).astype(np.uint8)
        unique = set(map(int, np.unique(label).tolist()))
        invalid = unique - self.valid_values
        if invalid:
            raise ValueError(f"{path}: invalid label values {sorted(invalid)}")
        label_map = results.get("label_map")
        if label_map:
            source = label.copy()
            for old_id, new_id in label_map.items():
                label[source == old_id] = new_id
        results["gt_seg_map"] = label
        results.setdefault("seg_fields", []).append("gt_seg_map")
        return results


@TRANSFORMS.register_module()
class RiverBankChangeAwareCrop(BaseTransform):
    """Crop A/B/label jointly while preferring windows with change pixels.

    This is a sampling operation, not synthetic label generation. It attempts
    several random crops and selects the first crop reaching the requested
    change-pixel count; otherwise it keeps the candidate with most change.
    """

    def __init__(
        self,
        crop_size=(256, 256),
        min_change_pixels: int = 8,
        attempts: int = 12,
        ignore_index: int = 255,
    ) -> None:
        self.crop_size = tuple(map(int, crop_size))
        self.min_change_pixels = int(min_change_pixels)
        self.attempts = int(attempts)
        self.ignore_index = int(ignore_index)

    def _bbox(self, height: int, width: int) -> Tuple[int, int, int, int]:
        crop_h, crop_w = self.crop_size
        if crop_h > height or crop_w > width:
            raise ValueError(f"Crop {self.crop_size} exceeds image {(height, width)}")
        y1 = np.random.randint(0, height - crop_h + 1)
        x1 = np.random.randint(0, width - crop_w + 1)
        return y1, y1 + crop_h, x1, x1 + crop_w

    @staticmethod
    def _crop(array: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        y1, y2, x1, x2 = bbox
        return array[y1:y2, x1:x2, ...]

    def transform(self, results: dict) -> dict:
        label = results["gt_seg_map"]
        height, width = label.shape
        best_bbox = None
        best_change = -1
        for _ in range(max(self.attempts, 1)):
            bbox = self._bbox(height, width)
            patch = self._crop(label, bbox)
            change = int(np.count_nonzero((patch == 1) | (patch == 2)))
            if change > best_change:
                best_bbox, best_change = bbox, change
            if change >= self.min_change_pixels:
                break
        assert best_bbox is not None
        results["img"] = [self._crop(image, best_bbox) for image in results["img"]]
        for key in results.get("seg_fields", []):
            results[key] = self._crop(results[key], best_bbox)
        results["img_shape"] = self.crop_size
        results["crop_bbox"] = best_bbox
        results["crop_change_pixels"] = best_change
        return results


@TRANSFORMS.register_module()
class RandomRotate90Pair(BaseTransform):
    """Rotate A, B and label together by k*90 degrees without interpolation."""

    def __init__(self, prob: float = 0.5) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be in [0, 1]")
        self.prob = float(prob)

    def transform(self, results: dict) -> dict:
        if np.random.rand() >= self.prob:
            return results
        k = int(np.random.randint(1, 4))
        results["img"] = [np.ascontiguousarray(np.rot90(image, k)) for image in results["img"]]
        for key in results.get("seg_fields", []):
            results[key] = np.ascontiguousarray(np.rot90(results[key], k))
        return results
