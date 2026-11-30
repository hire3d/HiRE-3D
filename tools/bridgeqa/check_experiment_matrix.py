"""Validate the merged ScanQA experiment configurations."""

import os
import sys
from pathlib import Path

from mmengine.config import Config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def dataset_config(cfg, split):
    dataset = cfg[f'{split}_dataloader']['dataset']
    while isinstance(dataset, dict) and 'dataset' in dataset:
        dataset = dataset['dataset']
    return dataset


def check_equal(errors, label, actual, expected):
    if actual != expected:
        errors.append(f'{label}: expected {expected!r}, got {actual!r}')


def scheduler_config(cfg, scheduler_type):
    matches = [
        scheduler for scheduler in cfg.param_scheduler
        if scheduler.type == scheduler_type
    ]
    if len(matches) != 1:
        raise ValueError(
            f'Expected one {scheduler_type} scheduler, got {len(matches)}.')
    return matches[0]


def load_config(relative_path):
    return Config.fromfile(str(PROJECT_ROOT / relative_path))


def check_scanqa(errors):
    matrix = {
        'A1': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-corrected-11510.py'),
        'A2': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-views.py'),
        'A3': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-views-prior.py'),
        'A3b': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-'
            'views-prior-batch2.py'),
        'A3c': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-'
            'views-prior-batch2-corrected.py'),
        'A4': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa.py'),
        'A4Corrected': (
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-'
            'corrected-batch2.py'),
    }
    configs = {name: load_config(path) for name, path in matrix.items()}
    a4_corrected_eval_batch1 = load_config(
        'configs/scanqa/'
        'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-'
        'batch2-eval-batch1.py')
    expected_maps = {
        'train': 'bridgeqa/precomputed/scanqa_i2t_hire_train.pkl',
        'val': 'bridgeqa/precomputed/scanqa_i2t_hire_val.pkl',
        'test': 'bridgeqa/precomputed/scanqa_i2t_hire_test.pkl',
    }

    for name, cfg in configs.items():
        check_equal(
            errors, f'{name} answer classes',
            cfg.model.qa_head.num_classes, 11510)
        check_equal(
            errors, f'{name} max epochs',
            cfg.train_cfg.max_epochs, 24)
        if name not in ('A4', 'A4Corrected'):
            check_equal(
                errors, f'{name} Bridge branch',
                cfg.model.get('bridgeqa_branch'), None)

    for split in ('train', 'val', 'test'):
        check_equal(
            errors, f'A1 {split} view mapping',
            dataset_config(configs['A1'], split).get('view_map_file'),
            None)
        for name in ('A2', 'A3', 'A3b', 'A3c', 'A4', 'A4Corrected'):
            check_equal(
                errors, f'{name} {split} view mapping',
                dataset_config(configs[name], split).get('view_map_file'),
                expected_maps[split])

    for name, cfg in configs.items():
        for split in ('val', 'test'):
            dataloader = cfg[f'{split}_dataloader']
            check_equal(
                errors, f'{name} {split} workers',
                dataloader.num_workers, 0)
            check_equal(
                errors, f'{name} {split} persistent workers',
                dataloader.persistent_workers, False)
            check_equal(
                errors, f'{name} {split} pin memory',
                dataloader.pin_memory, False)

    for name, cfg in configs.items():
        expected_preserve = name in ('A4', 'A4Corrected')
        for split in ('train', 'val', 'test'):
            check_equal(
                errors, f'{name} {split} preserve Bridge image',
                dataset_config(cfg, split).get(
                    'preserve_bridge_img', False),
                expected_preserve)

    check_equal(
        errors, 'A2 prior weight',
        configs['A2'].model.bridge_view_score_prior_weight, 0.0)
    for name in ('A3', 'A3b', 'A3c', 'A4', 'A4Corrected'):
        check_equal(
            errors, f'{name} prior weight',
            configs[name].model.bridge_view_score_prior_weight, 1.0)

    for name in ('A1', 'A2', 'A3'):
        check_equal(
            errors, f'{name} train batch size',
            configs[name].train_dataloader.batch_size, 24)
        check_equal(
            errors, f'{name} gradient accumulation',
            configs[name].optim_wrapper.accumulative_counts, 1)
    for name in ('A3b', 'A3c', 'A4', 'A4Corrected'):
        for split in ('train', 'val', 'test'):
            check_equal(
                errors, f'{name} {split} batch size',
                configs[name][f'{split}_dataloader'].batch_size, 2)
        check_equal(
            errors, f'{name} gradient accumulation',
            configs[name].optim_wrapper.accumulative_counts, 12)

    a3c = configs['A3c']
    a4 = configs['A4']
    a4_corrected = configs['A4Corrected']

    for label, cfg in (
            ('A3c', a3c),
            ('A4 corrected', a4_corrected),
            ('A4 corrected eval-batch1', a4_corrected_eval_batch1)):
        check_equal(
            errors, f'{label} freeze BN running stats',
            cfg.model.freeze_bn_running_stats, True)
        check_equal(
            errors, f'{label} freeze BN affine',
            cfg.model.freeze_bn_affine, False)
        check_equal(
            errors, f'{label} resume', cfg.resume, False)
        expected_checkpoint = os.getenv(
            'HIRE_A3_CHECKPOINT',
            str(Path(os.environ['HIRE_ROOT']) / 'work_dirs' /
                'scanqa_A3_views_prior' / 'best_EM@1_epoch_19.pth'))
        check_equal(errors, f'{label} load_from',
                    Path(cfg.load_from).resolve(),
                    Path(expected_checkpoint).resolve())
        check_equal(
            errors, f'{label} optimizer LR',
            cfg.optim_wrapper.optimizer.lr, 2e-6)
        check_equal(
            errors, f'{label} gradient accumulation',
            cfg.optim_wrapper.accumulative_counts, 12)
        linear = scheduler_config(cfg, 'LinearLR')
        check_equal(errors, f'{label} warmup begin', linear.begin, 0)
        check_equal(errors, f'{label} warmup end', linear.end, 6000)
        check_equal(
            errors, f'{label} warmup start factor',
            linear.start_factor, 0.05)

    check_equal(
        errors, 'A3c BN exclusions',
        list(a3c.model.freeze_bn_exclude_prefixes), [])
    for label, cfg in (
            ('A4 corrected', a4_corrected),
            ('A4 corrected eval-batch1', a4_corrected_eval_batch1)):
        check_equal(
            errors, f'{label} BN exclusions',
            list(cfg.model.freeze_bn_exclude_prefixes),
            ['bridgeqa_branch'])


    corrected_custom_keys = (
        a4_corrected.optim_wrapper.paramwise_cfg.custom_keys)
    check_equal(
        errors, 'A4 corrected Bridge LR multiplier',
        corrected_custom_keys['bridgeqa_branch'].lr_mult, 15.0)
    check_equal(
        errors, 'A4 corrected visual encoder LR multiplier',
        corrected_custom_keys[
            'bridgeqa_branch.model.visual_encoder'].lr_mult, 5.0)

    check_equal(
        errors, 'A3c/A4 corrected checkpoint parity',
        a4_corrected.load_from, a3c.load_from)
    check_equal(
        errors, 'A3c/A4 corrected HiRE LR parity',
        a4_corrected.optim_wrapper.optimizer.lr,
        a3c.optim_wrapper.optimizer.lr)
    check_equal(
        errors, 'A3c/A4 corrected warmup parity',
        scheduler_config(a4_corrected, 'LinearLR').end,
        scheduler_config(a3c, 'LinearLR').end)

    check_equal(
        errors, 'A4 Bridge answer classes',
        a4.model.bridgeqa_branch.num_answers, 11510)
    check_equal(
        errors, 'A4 decoder k_test',
        a4.model.bridgeqa_branch.k_test, 256)
    check_equal(
        errors, 'A4 score fusion weight',
        a4.model.bridgeqa_branch.score_fusion_weight, 0.5)
    check_equal(
        errors, 'A4 score fusion mode',
        a4.model.bridgeqa_branch.score_fusion_mode, 'confidence')
    check_equal(
        errors, 'A4 score fusion confidence floor',
        a4.model.bridgeqa_branch.confidence_floor, 0.05)
    check_equal(
        errors, 'A4 validation score variants',
        list(a4.val_evaluator.extra_pred_scores_suffix),
        ['_hire', '_bridge'])
    check_equal(
        errors, 'A4 test score variants',
        list(a4.test_evaluator.extra_pred_scores_suffix),
        ['_hire', '_bridge'])
    check_equal(
        errors, 'A4 corrected eval-batch1 train batch size',
        a4_corrected_eval_batch1.train_dataloader.batch_size, 2)
    check_equal(
        errors, 'A4 corrected eval-batch1 validation batch size',
        a4_corrected_eval_batch1.val_dataloader.batch_size, 1)
    check_equal(
        errors, 'A4 corrected eval-batch1 test batch size',
        a4_corrected_eval_batch1.test_dataloader.batch_size, 1)
    check_equal(
        errors, 'A4 corrected eval-batch1 decoder k_test',
        a4_corrected_eval_batch1.model.bridgeqa_branch.k_test, 256)
    check_equal(
        errors, 'ScanQA validation format_only',
        a4.val_evaluator.get('format_only', False), False)
    check_equal(
        errors, 'ScanQA public test format_only',
        a4.test_evaluator.get('format_only', False), True)
    check_equal(
        errors, 'ScanQA public test question file',
        dataset_config(a4, 'test').qa_file,
        'qa/ScanQA_v1.0_test_wo_obj.json')


def main():
    os.environ.setdefault('HIRE_ROOT', str(PROJECT_ROOT))
    errors = []
    check_scanqa(errors)
    if errors:
        print('Experiment matrix check failures:')
        for error in errors:
            print(f'- {error}')
        raise SystemExit(1)
    print('[OK] ScanQA A1/A2/A3/A3b/A3c/A4 experiment matrix')
    print('BridgeQA experiment matrix check passed.')


if __name__ == '__main__':
    main()
