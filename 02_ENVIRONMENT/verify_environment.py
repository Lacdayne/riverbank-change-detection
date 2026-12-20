#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, sys
from pathlib import Path

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

parser=argparse.ArgumentParser()
parser.add_argument('--open-cd-dir',default='/kaggle/working/open-cd-v3')
args=parser.parse_args()
open_cd=Path(args.open_cd_dir)
sys.path.insert(0,str(open_cd))

import numpy as np, scipy, cv2, matplotlib, torch
import mmcv, mmengine, mmseg, mmdet, mmpretrain
import opencd, riverbank_opencd
from opencd.registry import MODELS, METRICS, TRANSFORMS

expected={
 'numpy':'1.26.4','scipy':'1.12.0','mmcv':'2.1.0','mmengine':'0.10.1',
 'mmseg':'1.2.2','mmdet':'3.2.0','mmpretrain':'1.1.1'
}
actual={'numpy':np.__version__,'scipy':scipy.__version__,'mmcv':mmcv.__version__,
 'mmengine':mmengine.__version__,'mmseg':mmseg.__version__,'mmdet':mmdet.__version__,
 'mmpretrain':mmpretrain.__version__}
for key,val in expected.items():
    assert actual[key]==val,(key,actual[key],val)
assert cv2.__version__.startswith('4.10.')
assert torch.__version__.startswith('2.1.2')
assert torch.version.cuda=='11.8',torch.version.cuda
assert torch.cuda.is_available(),'CUDA GPU is required'
assert TRANSFORMS.get('RandomTemporalSwapPair') is not None
assert MODELS.get('RiverBankHierarchicalLoss') is not None
assert METRICS.get('RiverBankSelectionMetric') is not None
assert MODELS.get('TinyCDMultispectral') is not None
print('python =',sys.version)
print('torch =',torch.__version__)
print('CUDA build =',torch.version.cuda)
print('GPU =',torch.cuda.get_device_name(0))
print('numpy =',np.__version__)
print('scipy =',scipy.__version__)
print('opencv =',cv2.__version__)
print('matplotlib =',matplotlib.__version__,matplotlib.get_backend())
print('mmcv =',mmcv.__version__)
print('mmengine =',mmengine.__version__)
print('mmseg =',mmseg.__version__)
print('mmdet =',mmdet.__version__)
print('mmpretrain =',mmpretrain.__version__)
print('[PASS] Exact RiverBank Open-CD runtime is valid.')
