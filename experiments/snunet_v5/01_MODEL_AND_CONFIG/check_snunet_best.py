
from mmengine.config import Config
from mmengine.registry import init_default_scope
from opencd.registry import MODELS

import torch
import riverbank_opencd
import riverbank_opencd.riverbank_snunet_best


CONFIG_PATH = (
    '/kaggle/working/open-cd-v3/'
    'projects/vmd_riverbank/configs/v3/'
    'riverbank_snunet_best_v5.py'
)

cfg = Config.fromfile(CONFIG_PATH)

# Bắt buộc kích hoạt scope Open-CD trước khi build.
init_default_scope(
    cfg.get('default_scope', 'opencd')
)

model = MODELS.build(cfg.model)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(
    'Total parameters    :',
    f'{total_parameters:,}'
)

print(
    'Trainable parameters:',
    f'{trainable_parameters:,}'
)

model = model.cuda()
model.eval()

image_a = torch.randn(
    1,
    5,
    256,
    256,
    device='cuda',
)

image_b = torch.randn(
    1,
    5,
    256,
    256,
    device='cuda',
)

with torch.no_grad():
    features = model.backbone(
        image_a,
        image_b,
    )

print(
    'Backbone outputs:',
    [
        tuple(feature.shape)
        for feature in features
    ]
)

print(
    '[PASS] Model, custom loss and backbone '
    'were built successfully.'
)
