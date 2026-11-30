"""A3c: stable batch-2 continuation from the best A3 checkpoint."""

import os


_base_ = [
    './mv-scanqa-pointnetpp-swin-sbert-bridgeqa-views-prior-batch2.py'
]

project_root = os.getenv('HIRE_ROOT', os.getcwd())
a3_checkpoint = os.getenv(
    'HIRE_A3_CHECKPOINT',
    f'{project_root}/work_dirs/scanqa_A3_views_prior/'
    'best_EM@1_epoch_19.pth')

model = dict(
    freeze_bn_running_stats=True,
    freeze_bn_affine=False,
    freeze_bn_exclude_prefixes=())

optim_wrapper = dict(
    optimizer=dict(lr=2e-6),
    accumulative_counts=12)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=24,
        by_epoch=True,
        begin=0,
        end=24,
        convert_to_iter_based=True,
        eta_min_ratio=0.05),
    dict(
        type='LinearLR',
        start_factor=0.05,
        by_epoch=False,
        begin=0,
        end=6000),
]

load_from = a3_checkpoint
resume = False
