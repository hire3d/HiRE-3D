_base_ = [
    './mv-scanqa-pointnetpp-swin-sbert-bridgeqa-views-prior.py'
]

# Compute-protocol control for the full BridgeQA branch. It keeps the A3
# model unchanged while matching A4's micro-batch and gradient accumulation.
train_dataloader = dict(batch_size=2)
val_dataloader = dict(batch_size=2)
test_dataloader = dict(batch_size=2)

optim_wrapper = dict(accumulative_counts=12)
