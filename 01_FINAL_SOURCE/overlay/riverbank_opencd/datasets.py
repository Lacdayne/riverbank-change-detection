# -*- coding: utf-8 -*-
"""Dataset registration for VMD RiverBank."""
from opencd.registry import DATASETS
from opencd.datasets.basecddataset import _BaseCDDataset


@DATASETS.register_module()
class VMDRiverBankDataset(_BaseCDDataset):
    """Five-band bitemporal riverbank dataset with three directional classes."""

    METAINFO = dict(
        classes=("stable", "erosion", "deposition"),
        palette=((70, 70, 70), (220, 20, 60), (30, 144, 255)),
    )

    def __init__(self, img_suffix=".tif", seg_map_suffix=".tif", **kwargs):
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            format_seg_map=None,
            reduce_zero_label=False,
            ignore_index=255,
            **kwargs,
        )
