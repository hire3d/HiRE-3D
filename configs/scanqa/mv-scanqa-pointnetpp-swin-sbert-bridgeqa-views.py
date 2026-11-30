_base_ = [
    './mv-scanqa-pointnetpp-swin-sbert-corrected-11510.py'
]

train_view_map = 'bridgeqa/precomputed/scanqa_i2t_hire_train.pkl'
val_view_map = 'bridgeqa/precomputed/scanqa_i2t_hire_val.pkl'
test_view_map = 'bridgeqa/precomputed/scanqa_i2t_hire_test.pkl'

model = dict(bridge_view_score_prior_weight=0.0)

train_dataloader = dict(
    dataset=dict(
        dataset=dict(
            view_map_file=train_view_map,
            preserve_bridge_img=False)))
val_dataloader = dict(
    dataset=dict(
        view_map_file=val_view_map,
        preserve_bridge_img=False))
test_dataloader = dict(
    dataset=dict(
        view_map_file=test_view_map,
        preserve_bridge_img=False))
