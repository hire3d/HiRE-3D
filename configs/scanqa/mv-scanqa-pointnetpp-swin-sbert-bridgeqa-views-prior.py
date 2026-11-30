_base_ = [
    './mv-scanqa-pointnetpp-swin-sbert-bridgeqa-views.py'
]

model = dict(bridge_view_score_prior_weight=1.0)
