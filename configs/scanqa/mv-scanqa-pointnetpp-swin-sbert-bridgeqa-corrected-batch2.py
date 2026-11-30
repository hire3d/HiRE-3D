"""Corrected A4 using the same HiRE micro-batch protocol as A3c."""

import os


_base_ = ['./mv-scanqa-pointnetpp-swin-sbert-bridgeqa.py']

project_root = os.getenv('HIRE_ROOT', os.getcwd())
a3_checkpoint = os.getenv(
    'HIRE_A3_CHECKPOINT',
    f'{project_root}/work_dirs/scanqa_A3_views_prior/'
    'best_EM@1_epoch_19.pth')

model = dict(
    freeze_bn_running_stats=True,
    freeze_bn_affine=False,
    freeze_bn_exclude_prefixes=('bridgeqa_branch', ))

optim_wrapper = dict(
    optimizer=dict(lr=2e-6),
    accumulative_counts=12,
    paramwise_cfg=dict(
        custom_keys={
            'bridgeqa_branch': dict(lr_mult=15.0, decay_mult=0.0),
            'bridgeqa_branch.model.visual_encoder': dict(
                lr_mult=5.0, decay_mult=0.0),
        }))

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
