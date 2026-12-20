
from pathlib import Path
from mmengine.config import Config

BEST_CFG = Path(
    '/kaggle/working/open-cd-v3/'
    'projects/vmd_riverbank/configs/v3/'
    'riverbank_snunet_best_v5.py'
)

cfg = Config.fromfile(str(BEST_CFG))


def patch_loss(loss_cfg):
    if isinstance(loss_cfg, (list, tuple)):
        for item in loss_cfg:
            item['type'] = 'opencd.RiverBankBestLoss'
    else:
        loss_cfg['type'] = 'opencd.RiverBankBestLoss'


# Loss chính
patch_loss(
    cfg.model.decode_head.loss_decode
)

# Loss của các auxiliary head
aux_heads = cfg.model.get(
    'auxiliary_head',
    []
)

if not isinstance(
    aux_heads,
    (list, tuple)
):
    aux_heads = [aux_heads]

for head in aux_heads:
    patch_loss(
        head.loss_decode
    )

# Transform nâng cao
for transform in (
    cfg.train_dataloader
    .dataset
    .pipeline
):
    if transform.get('type') in {
        'SharedSpectralJitterPair',
        'opencd.SharedSpectralJitterPair',
    }:
        transform['type'] = (
            'opencd.SharedSpectralJitterPair'
        )

cfg.dump(str(BEST_CFG))

print(
    'Đã sửa registry scope:',
    BEST_CFG
)

print(
    'Main loss:',
    cfg.model.decode_head
    .loss_decode.type
)

for index, head in enumerate(
    aux_heads,
    start=1,
):
    print(
        f'Auxiliary loss {index}:',
        head.loss_decode.type
    )
