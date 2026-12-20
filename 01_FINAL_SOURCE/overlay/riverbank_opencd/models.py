# -*- coding: utf-8 -*-
"""Minimal multispectral/multiclass adaptations of Open-CD model components."""
from __future__ import annotations

import torch
import torch.nn as nn

from opencd.models.backbones.tinycd import (
    MixingMaskAttentionBlock,
    PixelwiseLinear,
    TinyCD,
)
from opencd.registry import MODELS


def _replace_first_conv(module: nn.Module, in_channels: int) -> bool:
    """Replace the first Conv2d recursively and preserve compatible weights."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            new_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups if child.groups == 1 else 1,
                bias=child.bias is not None,
                padding_mode=child.padding_mode,
            )
            with torch.no_grad():
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if child.weight.shape[1] == 3 and in_channels >= 3:
                    new_conv.weight[:, :3].copy_(child.weight)
                    if in_channels > 3:
                        mean_weight = child.weight.mean(dim=1, keepdim=True)
                        new_conv.weight[:, 3:].copy_(mean_weight.repeat(1, in_channels - 3, 1, 1))
                if child.bias is not None:
                    new_conv.bias.copy_(child.bias)
            setattr(module, name, new_conv)
            return True
        if _replace_first_conv(child, in_channels):
            return True
    return False


@MODELS.register_module()
class TinyCDMultispectral(TinyCD):
    """Open-CD TinyCD with only input/output layers adapted.

    * EfficientNet first convolution: 3 -> ``in_channels``.
    * Initial A/B mixing: 2*3 -> 2*``in_channels``.
    * Final classifier: 1 -> ``num_classes``.

    The encoder, intermediate mixing blocks, attention masks and decoder remain
    the Open-CD TinyCD implementation. Pretraining is disabled by default because
    RGB ImageNet weights do not directly match five Sentinel-2 bands.
    """

    def __init__(
        self,
        in_channels: int = 5,
        num_classes: int = 3,
        bkbn_name: str = "efficientnet_b4",
        pretrained: bool = False,
        output_layer_bkbn: str = "3",
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__(
            in_channels=3,
            bkbn_name=bkbn_name,
            pretrained=pretrained,
            output_layer_bkbn=output_layer_bkbn,
            freeze_backbone=freeze_backbone,
        )
        if not _replace_first_conv(self._backbone, int(in_channels)):
            raise RuntimeError("Could not locate TinyCD EfficientNet first convolution.")
        hidden_1 = max(10, int(in_channels) * 2)
        hidden_2 = max(5, int(in_channels))
        self._first_mix = MixingMaskAttentionBlock(
            int(in_channels) * 2,
            int(in_channels),
            [int(in_channels), hidden_1, hidden_2],
            [hidden_1, hidden_2, 1],
        )
        self._classify = PixelwiseLinear([32, 16], [16, int(num_classes)], nn.Identity())
