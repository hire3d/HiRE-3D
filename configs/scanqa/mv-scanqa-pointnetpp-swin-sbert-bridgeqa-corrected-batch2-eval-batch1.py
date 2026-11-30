"""Corrected A4 fallback that changes only evaluation batch size."""

_base_ = [
    './mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2.py'
]

val_dataloader = dict(batch_size=1)
test_dataloader = dict(batch_size=1)
