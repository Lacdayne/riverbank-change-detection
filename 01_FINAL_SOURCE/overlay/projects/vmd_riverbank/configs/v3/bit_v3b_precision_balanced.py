DATA_ROOT = '/kaggle/working/VMD-RiverBank-OpenCD-V3'
bit_norm_cfg = dict(requires_grad=True, type='LN')
classes = (
    'stable',
    'erosion',
    'deposition',
)
custom_imports = dict(
    allow_failed_imports=False, imports=[
        'riverbank_opencd',
    ])
data_preprocessor = dict(
    bgr_to_rgb=False,
    mean=[
        0.08686446151284218,
        0.07500217818728687,
        0.20531194455601287,
        0.14632912536192602,
        0.09999245158917383,
        0.08686446151284218,
        0.07500217818728687,
        0.20531194455601287,
        0.14632912536192602,
        0.09999245158917383,
    ],
    pad_val=0.0,
    seg_pad_val=255,
    size_divisor=32,
    std=[
        0.035625325819871316,
        0.04513137896249908,
        0.1390590250646265,
        0.09700853209018472,
        0.07827261595588147,
        0.035625325819871316,
        0.04513137896249908,
        0.1390590250646265,
        0.09700853209018472,
        0.07827261595588147,
    ],
    test_cfg=dict(size_divisor=32),
    type='opencd.DualInputSegDataPreProcessor')
default_hooks = dict(
    checkpoint=dict(
        by_epoch=True,
        interval=1,
        max_keep_ckpts=5,
        rule='greater',
        save_best='rb/Score_selection',
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=True, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(draw=False, interval=50, type='CDVisualizationHook'))
default_scope = 'opencd'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
fill_5 = [
    0.08686446151284218,
    0.07500217818728687,
    0.20531194455601287,
    0.14632912536192602,
    0.09999245158917383,
]
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True)
mean_5 = [
    0.08686446151284218,
    0.07500217818728687,
    0.20531194455601287,
    0.14632912536192602,
    0.09999245158917383,
]
model = dict(
    backbone=dict(
        contract_dilation=True,
        depth=18,
        dilations=(
            1,
            1,
            1,
        ),
        in_channels=5,
        init_cfg=None,
        norm_cfg=dict(requires_grad=True, type='BN'),
        norm_eval=False,
        num_stages=3,
        out_indices=(2, ),
        strides=(
            1,
            2,
            1,
        ),
        style='pytorch',
        type='mmseg.ResNetV1c'),
    backbone_inchannels=5,
    data_preprocessor=dict(
        bgr_to_rgb=False,
        mean=[
            0.08686446151284218,
            0.07500217818728687,
            0.20531194455601287,
            0.14632912536192602,
            0.09999245158917383,
            0.08686446151284218,
            0.07500217818728687,
            0.20531194455601287,
            0.14632912536192602,
            0.09999245158917383,
        ],
        pad_val=0.0,
        seg_pad_val=255,
        size_divisor=32,
        std=[
            0.035625325819871316,
            0.04513137896249908,
            0.1390590250646265,
            0.09700853209018472,
            0.07827261595588147,
            0.035625325819871316,
            0.04513137896249908,
            0.1390590250646265,
            0.09700853209018472,
            0.07827261595588147,
        ],
        test_cfg=dict(size_divisor=32),
        type='opencd.DualInputSegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        channels=32,
        dec_depth=8,
        drop_rate=0.0,
        embed_dims=64,
        enc_depth=1,
        enc_with_pos=True,
        in_channels=256,
        loss_decode=dict(
            direction_weight=0.25,
            focal_alpha=(
                0.2,
                1.0,
                1.0,
            ),
            focal_gamma=2.0,
            focal_weight=0.35,
            loss_name='loss_riverbank_hierarchical',
            smooth=1.0,
            tversky_alpha=0.55,
            tversky_beta=0.45,
            tversky_weight=0.4,
            type='RiverBankHierarchicalLoss'),
        norm_cfg=dict(requires_grad=True, type='LN'),
        num_classes=3,
        num_heads=8,
        token_len=4,
        type='BITHead',
        upsample_size=4,
        use_tokenizer=True),
    neck=dict(out_indices=(0, ), policy='concat', type='FeatureFusionNeck'),
    pretrained=None,
    test_cfg=dict(mode='whole'),
    train_cfg=dict(),
    type='SiamEncoderDecoder')
norm_cfg = dict(requires_grad=True, type='BN')
optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0, norm_type=2),
    loss_scale='dynamic',
    optimizer=dict(lr=0.0001, type='AdamW', weight_decay=0.0001),
    type='AmpOptimWrapper')
palette = (
    (
        70,
        70,
        70,
    ),
    (
        220,
        20,
        60,
    ),
    (
        30,
        144,
        255,
    ),
)
param_scheduler = [
    dict(begin=0, by_epoch=True, end=2, start_factor=0.1, type='LinearLR'),
    dict(
        T_max=98,
        begin=2,
        by_epoch=True,
        end=100,
        eta_min=1e-06,
        type='CosineAnnealingLR'),
]
randomness = dict(deterministic=False, seed=42)
resume = False
std_5 = [
    0.035625325819871316,
    0.04513137896249908,
    0.1390590250646265,
    0.09700853209018472,
    0.07827261595588147,
]
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='splits/test.txt',
        data_prefix=dict(
            img_path_from='test/A',
            img_path_to='test/B',
            seg_map_path='test/label'),
        data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'stable',
                'erosion',
                'deposition',
            ),
            palette=(
                (
                    70,
                    70,
                    70,
                ),
                (
                    220,
                    20,
                    60,
                ),
                (
                    30,
                    144,
                    255,
                ),
            )),
        pipeline=[
            dict(
                expected_bands=5,
                fill_values=[
                    0.08686446151284218,
                    0.07500217818728687,
                    0.20531194455601287,
                    0.14632912536192602,
                    0.09999245158917383,
                ],
                type='LoadMultiSpectralPairFromFile'),
            dict(type='LoadRiverBankAnnotations'),
            dict(type='MultiImgPackSegInputs'),
        ],
        seg_map_suffix='.tif',
        test_mode=True,
        type='VMDRiverBankDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_dataset = dict(
    ann_file='splits/test.txt',
    data_prefix=dict(
        img_path_from='test/A',
        img_path_to='test/B',
        seg_map_path='test/label'),
    data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
    img_suffix='.tif',
    metainfo=dict(
        classes=(
            'stable',
            'erosion',
            'deposition',
        ),
        palette=(
            (
                70,
                70,
                70,
            ),
            (
                220,
                20,
                60,
            ),
            (
                30,
                144,
                255,
            ),
        )),
    pipeline=[
        dict(
            expected_bands=5,
            fill_values=[
                0.08686446151284218,
                0.07500217818728687,
                0.20531194455601287,
                0.14632912536192602,
                0.09999245158917383,
            ],
            type='LoadMultiSpectralPairFromFile'),
        dict(type='LoadRiverBankAnnotations'),
        dict(type='MultiImgPackSegInputs'),
    ],
    seg_map_suffix='.tif',
    test_mode=True,
    type='VMDRiverBankDataset')
test_evaluator = [
    dict(iou_metrics=[
        'mIoU',
        'mFscore',
    ], type='mmseg.IoUMetric'),
    dict(type='RiverBankSelectionMetric'),
]
test_pipeline = [
    dict(
        expected_bands=5,
        fill_values=[
            0.08686446151284218,
            0.07500217818728687,
            0.20531194455601287,
            0.14632912536192602,
            0.09999245158917383,
        ],
        type='LoadMultiSpectralPairFromFile'),
    dict(type='LoadRiverBankAnnotations'),
    dict(type='MultiImgPackSegInputs'),
]
train_cfg = dict(max_epochs=100, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        ann_file='splits/train_v3_balanced.txt',
        data_prefix=dict(
            img_path_from='train/A',
            img_path_to='train/B',
            seg_map_path='train/label'),
        data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'stable',
                'erosion',
                'deposition',
            ),
            palette=(
                (
                    70,
                    70,
                    70,
                ),
                (
                    220,
                    20,
                    60,
                ),
                (
                    30,
                    144,
                    255,
                ),
            )),
        pipeline=[
            dict(
                expected_bands=5,
                fill_values=[
                    0.08686446151284218,
                    0.07500217818728687,
                    0.20531194455601287,
                    0.14632912536192602,
                    0.09999245158917383,
                ],
                type='LoadMultiSpectralPairFromFile'),
            dict(type='LoadRiverBankAnnotations'),
            dict(prob=0.5, type='RandomTemporalSwapPair'),
            dict(
                direction=[
                    'horizontal',
                    'vertical',
                ],
                prob=0.5,
                type='MultiImgRandomFlip'),
            dict(prob=0.5, type='RandomRotate90Pair'),
            dict(type='MultiImgPackSegInputs'),
        ],
        seg_map_suffix='.tif',
        type='VMDRiverBankDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_dataset = dict(
    ann_file='splits/train_v3_balanced.txt',
    data_prefix=dict(
        img_path_from='train/A',
        img_path_to='train/B',
        seg_map_path='train/label'),
    data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
    img_suffix='.tif',
    metainfo=dict(
        classes=(
            'stable',
            'erosion',
            'deposition',
        ),
        palette=(
            (
                70,
                70,
                70,
            ),
            (
                220,
                20,
                60,
            ),
            (
                30,
                144,
                255,
            ),
        )),
    pipeline=[
        dict(
            expected_bands=5,
            fill_values=[
                0.08686446151284218,
                0.07500217818728687,
                0.20531194455601287,
                0.14632912536192602,
                0.09999245158917383,
            ],
            type='LoadMultiSpectralPairFromFile'),
        dict(type='LoadRiverBankAnnotations'),
        dict(prob=0.5, type='RandomTemporalSwapPair'),
        dict(
            direction=[
                'horizontal',
                'vertical',
            ],
            prob=0.5,
            type='MultiImgRandomFlip'),
        dict(prob=0.5, type='RandomRotate90Pair'),
        dict(type='MultiImgPackSegInputs'),
    ],
    seg_map_suffix='.tif',
    type='VMDRiverBankDataset')
train_pipeline = [
    dict(
        expected_bands=5,
        fill_values=[
            0.08686446151284218,
            0.07500217818728687,
            0.20531194455601287,
            0.14632912536192602,
            0.09999245158917383,
        ],
        type='LoadMultiSpectralPairFromFile'),
    dict(type='LoadRiverBankAnnotations'),
    dict(prob=0.5, type='RandomTemporalSwapPair'),
    dict(
        direction=[
            'horizontal',
            'vertical',
        ],
        prob=0.5,
        type='MultiImgRandomFlip'),
    dict(prob=0.5, type='RandomRotate90Pair'),
    dict(type='MultiImgPackSegInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='splits/val.txt',
        data_prefix=dict(
            img_path_from='val/A',
            img_path_to='val/B',
            seg_map_path='val/label'),
        data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'stable',
                'erosion',
                'deposition',
            ),
            palette=(
                (
                    70,
                    70,
                    70,
                ),
                (
                    220,
                    20,
                    60,
                ),
                (
                    30,
                    144,
                    255,
                ),
            )),
        pipeline=[
            dict(
                expected_bands=5,
                fill_values=[
                    0.08686446151284218,
                    0.07500217818728687,
                    0.20531194455601287,
                    0.14632912536192602,
                    0.09999245158917383,
                ],
                type='LoadMultiSpectralPairFromFile'),
            dict(type='LoadRiverBankAnnotations'),
            dict(type='MultiImgPackSegInputs'),
        ],
        seg_map_suffix='.tif',
        test_mode=True,
        type='VMDRiverBankDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_dataset = dict(
    ann_file='splits/val.txt',
    data_prefix=dict(
        img_path_from='val/A', img_path_to='val/B', seg_map_path='val/label'),
    data_root='/kaggle/working/VMD-RiverBank-OpenCD-V3',
    img_suffix='.tif',
    metainfo=dict(
        classes=(
            'stable',
            'erosion',
            'deposition',
        ),
        palette=(
            (
                70,
                70,
                70,
            ),
            (
                220,
                20,
                60,
            ),
            (
                30,
                144,
                255,
            ),
        )),
    pipeline=[
        dict(
            expected_bands=5,
            fill_values=[
                0.08686446151284218,
                0.07500217818728687,
                0.20531194455601287,
                0.14632912536192602,
                0.09999245158917383,
            ],
            type='LoadMultiSpectralPairFromFile'),
        dict(type='LoadRiverBankAnnotations'),
        dict(type='MultiImgPackSegInputs'),
    ],
    seg_map_suffix='.tif',
    test_mode=True,
    type='VMDRiverBankDataset')
val_evaluator = [
    dict(iou_metrics=[
        'mIoU',
        'mFscore',
    ], type='mmseg.IoUMetric'),
    dict(type='RiverBankSelectionMetric'),
]
vis_backends = [
    dict(type='CDLocalVisBackend'),
]
visualizer = dict(
    alpha=0.8,
    name='visualizer',
    type='CDLocalVisualizer',
    vis_backends=[
        dict(type='CDLocalVisBackend'),
    ])
work_dir = '/kaggle/working/vmd_bit_v3_runs/bit_v3b_full100'
