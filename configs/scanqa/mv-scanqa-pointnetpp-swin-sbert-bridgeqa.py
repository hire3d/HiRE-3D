import os

_base_ = ['./mv-scanqa-pointnetpp-swin-sbert-12xb12.py']

project_root = os.getenv('HIRE_ROOT', os.getcwd())
bridgeqa_root = f'{project_root}/pretrained/bridgeqa'

custom_imports = dict(
    imports=[
        'embodiedqa.models.necks.view_gnn_encoder',
        'embodiedqa.models.necks.intra_view_attention',
        'embodiedqa.models.layers.fusion_layers.unified_fusion_model',
        'embodiedqa.models.bridgeqa.branch',
    ],
    allow_failed_imports=False)

bridge_train_view_map_file = \
    'bridgeqa/precomputed/scanqa_i2t_hire_train.pkl'
bridge_val_view_map_file = \
    'bridgeqa/precomputed/scanqa_i2t_hire_val.pkl'
bridge_test_view_map_file = \
    'bridgeqa/precomputed/scanqa_i2t_hire_test.pkl'
bridge_answer_vocab_file = \
    'bridgeqa/precomputed/scanqa_answer_vocab_train_val.json'
bridge_num_answers = 11510

model = dict(
    bridge_view_score_prior_weight=1.0,
    qa_head=dict(num_classes=bridge_num_answers),
    bridgeqa_branch=dict(
        type='BridgeQABranch',
        num_answers=bridge_num_answers,
        scene_size=768,
        pretrained=(
            f'{bridgeqa_root}/ckpts/model_base_vqa_capfilt_large.pth'),
        tokenizer_name_or_path=(
            f'{bridgeqa_root}/tokenizer/bert-base-uncased'),
        answer_vocab_file=(
            f'{project_root}/data/{bridge_answer_vocab_file}'),
        image_size=480,
        vit='base',
        use_text_decoder=True,
        share_decoder=True,
        use_scene_classifier=False,
        use_scene_classifier_2d3d=False,
        k_test=256,
        # BridgeQA's released VQA recipe weights answer decoding by 3.0.
        decoder_loss_weight=3.0,
        score_fusion_weight=0.5,
        score_fusion_mode='confidence',
        confidence_floor=0.05,
        freeze_visual_encoder=False))

# BLIP at 480x480 is much heavier than the original frozen Swin branch.
# Gradient accumulation preserves the baseline's effective batch size of 24.
train_dataloader = dict(
    batch_size=2,
    dataset=dict(
        dataset=dict(
            view_map_file=bridge_train_view_map_file,
            answer_vocab_file=bridge_answer_vocab_file,
            preserve_bridge_img=True)))
val_dataloader = dict(
    batch_size=2,
    dataset=dict(
        view_map_file=bridge_val_view_map_file,
        answer_vocab_file=bridge_answer_vocab_file,
        preserve_bridge_img=True))
test_dataloader = dict(
    batch_size=2,
    dataset=dict(
        view_map_file=bridge_test_view_map_file,
        answer_vocab_file=bridge_answer_vocab_file,
        preserve_bridge_img=True))

val_evaluator = dict(
    extra_pred_scores_suffix=['_hire', '_bridge'])
test_evaluator = dict(
    extra_pred_scores_suffix=['_hire', '_bridge'])

optim_wrapper = dict(
    accumulative_counts=12,
    paramwise_cfg=dict(
        custom_keys={
            # Base LR is 2e-5: BLIP 2D receives 1e-5 and Twin/decoder 3e-5.
            'bridgeqa_branch': dict(lr_mult=1.5, decay_mult=0.0),
            'bridgeqa_branch.model.visual_encoder': dict(
                lr_mult=0.5, decay_mult=0.0),
        }))
