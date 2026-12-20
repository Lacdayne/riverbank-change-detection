#!/usr/bin/env python3
import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import sys
import cv2
import numpy as np
import scipy
import torch
import mmcv
import mmengine
import mmseg
import mmdet
import mmpretrain
import opencd
import riverbank_opencd

from opencd.registry import METRICS, MODELS, TRANSFORMS

assert np.__version__ == "1.26.4"
assert scipy.__version__ == "1.12.0"
assert cv2.__version__.startswith("4.10.")
assert torch.__version__.startswith("2.1.2")
assert torch.cuda.is_available()

assert TRANSFORMS.get("RandomTemporalSwapPair") is not None
assert MODELS.get("RiverBankHierarchicalLoss") is not None
assert METRICS.get("RiverBankSelectionMetric") is not None
assert MODELS.get("TinyCDMultispectral") is not None

print("Python =", sys.version)
print("NumPy =", np.__version__)
print("SciPy =", scipy.__version__)
print("OpenCV =", cv2.__version__)
print("Torch =", torch.__version__)
print("GPU =", torch.cuda.get_device_name(0))
print("MMCV =", mmcv.__version__)
print("MMEngine =", mmengine.__version__)
print("MMSeg =", mmseg.__version__)
print("MMDet =", mmdet.__version__)
print("MMPretrain =", mmpretrain.__version__)
print("[PASS] Final Riverbank runtime is valid.")
