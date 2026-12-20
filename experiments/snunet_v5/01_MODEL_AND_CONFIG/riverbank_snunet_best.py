# -*- coding: utf-8 -*-
"""Advanced SNUNet-style model for VMD RiverBank Sentinel-2.

Designed for the exact Open-CD v1.1.0 / MMEngine 0.10.1 bundle supplied by
this project. The backbone keeps the dense Siamese nested-decoder idea of
SNUNet-CD, while adding multispectral indices, symmetric temporal interaction,
large-context fusion, dynamic multi-scale fusion, edge guidance and deep
supervision outputs.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.transforms import BaseTransform
from opencd.registry import MODELS, TRANSFORMS


def _gn_groups(channels: int) -> int:
    for groups in (16, 8, 4, 2):
        if channels % groups == 0 and channels // groups >= 2:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        activate: bool = True,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.norm = nn.GroupNorm(_gn_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True) if activate else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualDenseBlock(nn.Module):
    """Two-convolution residual block used throughout the nested decoder."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = ConvGNAct(in_channels, out_channels, 3)
        self.conv2 = ConvGNAct(out_channels, out_channels, 3, activate=False)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.GroupNorm(_gn_groups(out_channels), out_channels),
            )
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return self.act(x + residual)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        maximum = F.adaptive_max_pool2d(x, 1)
        weight = torch.sigmoid(self.mlp(avg) + self.mlp(maximum))
        return x * weight


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.amax(x, dim=1, keepdim=True)
        weight = torch.sigmoid(self.conv(torch.cat([avg, maximum], dim=1)))
        return x * weight


class SpectralStem(nn.Module):
    """Separate raw-band and spectral-index branches with attention fusion."""

    def __init__(self, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        index_channels = max(8, out_channels // 2)
        self.raw = nn.Sequential(
            ConvGNAct(5, out_channels, 3),
            ResidualDenseBlock(out_channels, out_channels, dropout),
        )
        self.indices = nn.Sequential(
            ConvGNAct(4, index_channels, 1),
            ConvGNAct(index_channels, index_channels, 3),
        )
        self.fuse = ResidualDenseBlock(
            out_channels + index_channels,
            out_channels,
            dropout,
        )
        self.channel = ChannelAttention(out_channels, reduction=4)

    def forward(
        self,
        normalized_bands: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.raw(normalized_bands)
        idx = self.indices(indices)
        fused = self.fuse(torch.cat([raw, idx], dim=1))
        return fused + self.channel(fused)


class TemporalInteractionBlock(nn.Module):
    """Explicit symmetric and directional interaction for a bi-temporal pair."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.reduce = ConvGNAct(channels * 5, channels, 1)
        self.local = ConvGNAct(
            channels, channels, 3, groups=channels
        )
        self.context2 = ConvGNAct(
            channels, channels, 3, dilation=2, groups=channels
        )
        self.context4 = ConvGNAct(
            channels, channels, 3, dilation=4, groups=channels
        )
        self.mix = ResidualDenseBlock(channels * 3, channels, dropout)
        self.abs_projection = ConvGNAct(channels, channels, 1, activate=False)
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        absolute = torch.abs(b - a)
        signed = torch.tanh(b - a)
        product = a * b
        x = torch.cat([a, b, absolute, signed, product], dim=1)
        x = self.reduce(x)
        x = self.mix(
            torch.cat(
                [self.local(x), self.context2(x), self.context4(x)],
                dim=1,
            )
        )
        x = x + self.abs_projection(absolute)
        x = self.channel(x)
        return self.spatial(x)


class GlobalContextBlock(nn.Module):
    """ASPP-like local/global context block at the deepest scale."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.branch1 = ConvGNAct(channels, channels, 1)
        self.branch2 = ConvGNAct(
            channels, channels, 3, dilation=2, groups=channels
        )
        self.branch4 = ConvGNAct(
            channels, channels, 3, dilation=4, groups=channels
        )
        self.global_projection = ConvGNAct(channels, channels, 1)
        self.fuse = ResidualDenseBlock(channels * 4, channels, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_feature = F.adaptive_avg_pool2d(x, 1)
        global_feature = self.global_projection(global_feature)
        global_feature = F.interpolate(
            global_feature,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = torch.cat(
            [
                self.branch1(x),
                self.branch2(x),
                self.branch4(x),
                global_feature,
            ],
            dim=1,
        )
        return x + self.fuse(fused)


class UpProject(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            bias=False,
        )
        self.norm = nn.GroupNorm(_gn_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.up(x)))


class DynamicScaleFusion(nn.Module):
    """Content-adaptive fusion of four dense high-resolution decoder nodes."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.scorers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(channels, max(4, channels // 4), 1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(max(4, channels // 4), 1, 1),
                )
                for _ in range(4)
            ]
        )
        merged_channels = channels * 4
        self.channel = ChannelAttention(merged_channels, reduction=8)
        self.refine = ResidualDenseBlock(
            merged_channels,
            merged_channels,
            dropout,
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError("DynamicScaleFusion expects four feature maps.")
        scores = torch.cat(
            [scorer(feature) for scorer, feature in zip(self.scorers, features)],
            dim=1,
        )
        weights = torch.softmax(scores, dim=1)
        weighted = [
            feature * (1.0 + weights[:, i : i + 1] * 4.0)
            for i, feature in enumerate(features)
        ]
        merged = torch.cat(weighted, dim=1)
        return self.refine(merged + self.channel(merged))


@MODELS.register_module()
class RiverBankSNUNetBest(nn.Module):
    """Multispectral, temporal-interaction and edge-guided dense SNUNet.

    Output tuple layout:
        0: x0_1 (auxiliary)
        1: x0_2 (auxiliary)
        2: x0_3 (auxiliary)
        3: x0_4 (auxiliary)
        4: dynamically fused final feature for the main head
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channel: int = 20,
        dropout: float = 0.06,
        band_mean: Sequence[float] = (
            0.08686446151284218,
            0.07500217818728687,
            0.20531194455601287,
            0.14632912536192602,
            0.09999245158917383,
        ),
        band_std: Sequence[float] = (
            0.035625325819871316,
            0.04513137896249908,
            0.1390590250646265,
            0.09700853209018472,
            0.07827261595588147,
        ),
    ) -> None:
        super().__init__()
        if int(in_channels) != 5:
            raise ValueError("RiverBankSNUNetBest requires five Sentinel-2 bands.")

        c0 = int(base_channel)
        channels = [c0, c0 * 2, c0 * 4, c0 * 8, c0 * 16]
        c0, c1, c2, c3, c4 = channels

        self.register_buffer(
            "band_mean",
            torch.tensor(band_mean, dtype=torch.float32).view(1, 5, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "band_std",
            torch.tensor(band_std, dtype=torch.float32).view(1, 5, 1, 1),
            persistent=False,
        )

        self.pool = nn.MaxPool2d(2, 2)
        self.stem = SpectralStem(c0, dropout)
        self.enc1 = ResidualDenseBlock(c0, c1, dropout)
        self.enc2 = ResidualDenseBlock(c1, c2, dropout)
        self.enc3 = ResidualDenseBlock(c2, c3, dropout)
        self.enc4 = ResidualDenseBlock(c3, c4, dropout)

        self.temporal0 = TemporalInteractionBlock(c0, dropout)
        self.temporal1 = TemporalInteractionBlock(c1, dropout)
        self.temporal2 = TemporalInteractionBlock(c2, dropout)
        self.temporal3 = TemporalInteractionBlock(c3, dropout)
        self.temporal4 = TemporalInteractionBlock(c4, dropout)
        self.global_context = GlobalContextBlock(c4, dropout)

        self.up4 = UpProject(c4, c3)
        self.up3_raw = UpProject(c3, c2)
        self.up2_raw = UpProject(c2, c1)
        self.up1_raw = UpProject(c1, c0)

        self.up3_1 = UpProject(c3, c2)
        self.up2_1 = UpProject(c2, c1)
        self.up1_1 = UpProject(c1, c0)
        self.up2_2 = UpProject(c2, c1)
        self.up1_2 = UpProject(c1, c0)
        self.up1_3 = UpProject(c1, c0)

        # Dense nested decoder with an explicit temporal feature at every node.
        self.dec3_1 = ResidualDenseBlock(c3 * 4, c3, dropout)
        self.dec2_1 = ResidualDenseBlock(c2 * 4, c2, dropout)
        self.dec1_1 = ResidualDenseBlock(c1 * 4, c1, dropout)
        self.dec0_1 = ResidualDenseBlock(c0 * 4, c0, dropout)

        self.dec2_2 = ResidualDenseBlock(c2 * 5, c2, dropout)
        self.dec1_2 = ResidualDenseBlock(c1 * 5, c1, dropout)
        self.dec0_2 = ResidualDenseBlock(c0 * 5, c0, dropout)

        self.dec1_3 = ResidualDenseBlock(c1 * 6, c1, dropout)
        self.dec0_3 = ResidualDenseBlock(c0 * 6, c0, dropout)
        self.dec0_4 = ResidualDenseBlock(c0 * 7, c0, dropout)

        self.scale_fusion = DynamicScaleFusion(c0, dropout)
        self.edge_gate = nn.Sequential(
            ConvGNAct(c0, c0, 3),
            nn.Conv2d(c0, 1, 1),
            nn.Sigmoid(),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _spectral_indices(self, normalized: torch.Tensor) -> torch.Tensor:
        reflectance = normalized * self.band_std + self.band_mean
        reflectance = reflectance.clamp(min=0.0, max=1.5)
        green, red, nir, swir1, swir2 = torch.chunk(reflectance, 5, dim=1)
        eps = 1e-5
        ndvi = (nir - red) / (nir + red + eps)
        mndwi = (green - swir1) / (green + swir1 + eps)
        ndmi = (nir - swir1) / (nir + swir1 + eps)
        nbr = (nir - swir2) / (nir + swir2 + eps)
        indices = torch.cat([ndvi, mndwi, ndmi, nbr], dim=1)
        return torch.nan_to_num(indices, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

    def _encode(self, x: torch.Tensor):
        x0 = self.stem(x, self._spectral_indices(x))
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        return x0, x1, x2, x3, x4

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor):
        a0, a1, a2, a3, a4 = self._encode(x_a)
        b0, b1, b2, b3, b4 = self._encode(x_b)

        t0 = self.temporal0(a0, b0)
        t1 = self.temporal1(a1, b1)
        t2 = self.temporal2(a2, b2)
        t3 = self.temporal3(a3, b3)
        t4 = self.global_context(self.temporal4(a4, b4))

        x3_1 = self.dec3_1(torch.cat([a3, b3, t3, self.up4(t4)], dim=1))
        x2_1 = self.dec2_1(torch.cat([a2, b2, t2, self.up3_raw(t3)], dim=1))
        x1_1 = self.dec1_1(torch.cat([a1, b1, t1, self.up2_raw(t2)], dim=1))
        x0_1 = self.dec0_1(torch.cat([a0, b0, t0, self.up1_raw(t1)], dim=1))

        x2_2 = self.dec2_2(
            torch.cat([a2, b2, t2, x2_1, self.up3_1(x3_1)], dim=1)
        )
        x1_2 = self.dec1_2(
            torch.cat([a1, b1, t1, x1_1, self.up2_1(x2_1)], dim=1)
        )
        x0_2 = self.dec0_2(
            torch.cat([a0, b0, t0, x0_1, self.up1_1(x1_1)], dim=1)
        )

        x1_3 = self.dec1_3(
            torch.cat([a1, b1, t1, x1_1, x1_2, self.up2_2(x2_2)], dim=1)
        )
        x0_3 = self.dec0_3(
            torch.cat([a0, b0, t0, x0_1, x0_2, self.up1_2(x1_2)], dim=1)
        )
        x0_4 = self.dec0_4(
            torch.cat(
                [a0, b0, t0, x0_1, x0_2, x0_3, self.up1_3(x1_3)],
                dim=1,
            )
        )

        fused = self.scale_fusion([x0_1, x0_2, x0_3, x0_4])
        fused = fused * (1.0 + 0.5 * self.edge_gate(t0))
        return (x0_1, x0_2, x0_3, x0_4, fused)


@MODELS.register_module()
class RiverBankBestLoss(nn.Module):
    """Directional composite loss with class Dice and boundary supervision."""

    def __init__(
        self,
        focal_weight: float = 0.25,
        change_weight: float = 0.25,
        direction_weight: float = 0.20,
        class_dice_weight: float = 0.20,
        boundary_weight: float = 0.10,
        focal_gamma: float = 2.0,
        focal_alpha: Sequence[float] = (0.15, 1.0, 1.15),
        tversky_alpha: float = 0.55,
        tversky_beta: float = 0.45,
        smooth: float = 1.0,
        loss_weight: float = 1.0,
        loss_name: str = "loss_riverbank_best",
    ) -> None:
        super().__init__()
        self.focal_weight = float(focal_weight)
        self.change_weight = float(change_weight)
        self.direction_weight = float(direction_weight)
        self.class_dice_weight = float(class_dice_weight)
        self.boundary_weight = float(boundary_weight)
        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.smooth = float(smooth)
        self.loss_weight = float(loss_weight)
        self._loss_name = str(loss_name)
        self.register_buffer(
            "focal_alpha",
            torch.tensor(focal_alpha, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "direction_class_weight",
            torch.tensor([1.0, 1.15], dtype=torch.float32),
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
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        target = target.long()
        valid = target != int(ignore_index)
        if not torch.any(valid):
            return pred.sum() * 0.0

        safe = target.clone()
        safe[~valid] = 0
        probability = torch.softmax(pred, dim=1)

        ce_map = F.cross_entropy(pred, safe, reduction="none")
        p_target = probability.gather(1, safe.unsqueeze(1)).squeeze(1)
        p_target = p_target.clamp(1e-6, 1.0)
        alpha = self.focal_alpha.to(device=pred.device, dtype=pred.dtype)
        focal = (
            alpha[safe]
            * torch.pow(1.0 - p_target, self.focal_gamma)
            * ce_map
        )[valid].mean()

        change_probability = probability[:, 1] + probability[:, 2]
        change_target = (safe > 0).to(pred.dtype)
        p_change = change_probability[valid]
        t_change = change_target[valid]
        tp = torch.sum(p_change * t_change)
        fp = torch.sum(p_change * (1.0 - t_change))
        fn = torch.sum((1.0 - p_change) * t_change)
        tversky = (tp + self.smooth) / (
            tp
            + self.tversky_alpha * fp
            + self.tversky_beta * fn
            + self.smooth
        )
        change_loss = 1.0 - tversky

        change_mask = valid & (safe > 0)
        if torch.any(change_mask):
            direction_logits = pred[:, 1:3].permute(0, 2, 3, 1)[change_mask]
            direction_target = safe[change_mask] - 1
            direction_loss = F.cross_entropy(
                direction_logits,
                direction_target,
                weight=self.direction_class_weight.to(
                    device=pred.device, dtype=pred.dtype
                ),
            )
        else:
            direction_loss = pred.sum() * 0.0

        dice_losses = []
        valid_float = valid.to(pred.dtype)
        for class_index in (1, 2):
            p_class = probability[:, class_index] * valid_float
            t_class = (safe == class_index).to(pred.dtype) * valid_float
            intersection = torch.sum(p_class * t_class)
            denominator = torch.sum(p_class) + torch.sum(t_class)
            dice_losses.append(
                1.0 - (2.0 * intersection + self.smooth) / (
                    denominator + self.smooth
                )
            )
        class_dice_loss = torch.stack(dice_losses).mean()

        boundary = torch.zeros_like(valid)
        horizontal = (
            valid[:, :, 1:]
            & valid[:, :, :-1]
            & (safe[:, :, 1:] != safe[:, :, :-1])
        )
        vertical = (
            valid[:, 1:, :]
            & valid[:, :-1, :]
            & (safe[:, 1:, :] != safe[:, :-1, :])
        )
        boundary[:, :, 1:] |= horizontal
        boundary[:, :, :-1] |= horizontal
        boundary[:, 1:, :] |= vertical
        boundary[:, :-1, :] |= vertical
        boundary = (
            F.max_pool2d(
                boundary.to(pred.dtype).unsqueeze(1),
                kernel_size=3,
                stride=1,
                padding=1,
            ).squeeze(1)
            > 0
        ) & valid
        if torch.any(boundary):
            boundary_loss = ce_map[boundary].mean()
        else:
            boundary_loss = pred.sum() * 0.0

        total = (
            self.focal_weight * focal
            + self.change_weight * change_loss
            + self.direction_weight * direction_loss
            + self.class_dice_weight * class_dice_loss
            + self.boundary_weight * boundary_loss
        )
        return self.loss_weight * total


@TRANSFORMS.register_module()
class SharedSpectralJitterPair(BaseTransform):
    """Use the same spectral perturbation for both dates to avoid fake change."""

    def __init__(
        self,
        prob: float = 0.65,
        gain_range=(0.96, 1.04),
        offset_range=(-0.004, 0.004),
        clip_range=(0.0, 1.2),
    ) -> None:
        self.prob = float(prob)
        self.gain_range = tuple(map(float, gain_range))
        self.offset_range = tuple(map(float, offset_range))
        self.clip_range = tuple(map(float, clip_range))

    def transform(self, results: dict) -> dict:
        if np.random.rand() >= self.prob:
            return results
        images = results.get("img")
        if images is None or len(images) != 2:
            raise ValueError("SharedSpectralJitterPair expects two HWC images.")
        channels = images[0].shape[-1]
        gain = np.random.uniform(
            *self.gain_range, size=(1, 1, channels)
        ).astype(np.float32)
        offset = np.random.uniform(
            *self.offset_range, size=(1, 1, channels)
        ).astype(np.float32)
        lo, hi = self.clip_range
        results["img"] = [
            np.ascontiguousarray(
                np.clip(image.astype(np.float32) * gain + offset, lo, hi)
            )
            for image in images
        ]
        return results
