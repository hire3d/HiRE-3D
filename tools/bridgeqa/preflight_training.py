"""Validate the runtime checkout and model constructor before training."""

import argparse
import inspect
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mmengine.config import Config

import embodiedqa
import embodiedqa.models  # noqa: F401
from embodiedqa.registry import MODELS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--metadata-out')
    return parser.parse_args()


def unwrap_dataset(dataset):
    while isinstance(dataset, dict) and 'dataset' in dataset:
        dataset = dataset['dataset']
    return dataset


def require_file(path, label):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'Missing or empty {label}: {path}')
    print(f'[OK] {label}: {path}')
    return path


def answer_vocabulary_size(path):
    with path.open('r', encoding='utf-8') as file:
        raw = json.load(file)
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        if 'answers' in raw[0]:
            answers = sorted({
                answer for item in raw for answer in item['answers']
            })
        else:
            answers = sorted(raw[0].keys())
    elif isinstance(raw, list):
        answers = list(raw)
    elif isinstance(raw, dict):
        answers = sorted(raw.keys())
    else:
        raise TypeError(f'Unsupported answer vocabulary format: {path}')
    if len(answers) != len(set(answers)):
        raise ValueError(f'Answer vocabulary contains duplicates: {path}')
    return len(answers)


def check_data_assets(cfg):
    for split in ('train', 'val', 'test'):
        dataset = unwrap_dataset(cfg[f'{split}_dataloader']['dataset'])
        mapping = dataset.get('view_map_file')
        if not mapping:
            continue
        data_root = Path(dataset.get('data_root', ''))
        mapping_path = Path(mapping)
        if not mapping_path.is_absolute():
            mapping_path = PROJECT_ROOT / data_root / mapping_path
        require_file(mapping_path, f'{split} view mapping')


def check_bridge_assets(cfg):
    branch = cfg.model.get('bridgeqa_branch')
    if branch is None:
        return

    checkpoint = require_file(branch.pretrained, 'BridgeQA checkpoint')
    tokenizer = Path(branch.tokenizer_name_or_path)
    require_file(tokenizer / 'vocab.txt', 'BridgeQA tokenizer vocabulary')
    require_file(
        tokenizer / 'tokenizer_config.json',
        'BridgeQA tokenizer configuration')
    vocabulary = require_file(
        branch.answer_vocab_file, 'BridgeQA answer vocabulary')
    vocabulary_size = answer_vocabulary_size(vocabulary)
    if vocabulary_size != branch.num_answers:
        raise ValueError(
            'BridgeQA answer vocabulary/model mismatch: '
            f'{vocabulary_size} != {branch.num_answers}')
    if not 1 <= branch.k_test <= branch.num_answers:
        raise ValueError(
            f'Invalid BridgeQA k_test={branch.k_test} for '
            f'{branch.num_answers} answers.')

    for split in ('train', 'val', 'test'):
        dataset = unwrap_dataset(cfg[f'{split}_dataloader']['dataset'])
        if not dataset.get('preserve_bridge_img', False):
            raise ValueError(
                f'{split} dataset must preserve bridge_img for the full '
                'BridgeQA branch.')
    for split in ('val', 'test'):
        suffixes = list(
            cfg[f'{split}_evaluator'].get(
                'extra_pred_scores_suffix', ()))
        if suffixes != ['_hire', '_bridge']:
            raise ValueError(
                f'{split} evaluator must collect HiRE and Bridge score '
                f'variants, got {suffixes}.')
    print(f'[OK] BridgeQA checkpoint size: {checkpoint.stat().st_size} bytes')
    print(f'[OK] BridgeQA answer vocabulary size: {vocabulary_size}')
    print(f'[OK] BridgeQA decoder k_test: {branch.k_test}')
    print('[OK] BridgeQA image and three-way metric contracts')


def protocol_summary(cfg):
    model = cfg.model
    optimizer = cfg.optim_wrapper.optimizer
    linear_schedulers = [
        scheduler for scheduler in cfg.get('param_scheduler', [])
        if scheduler.type == 'LinearLR'
    ]
    if len(linear_schedulers) > 1:
        raise ValueError(
            f'Expected at most one LinearLR, got {len(linear_schedulers)}.')
    warmup_end = (
        linear_schedulers[0].end if linear_schedulers else None)
    return {
        'load_from': cfg.get('load_from'),
        'resume': bool(cfg.get('resume', False)),
        'freeze_bn_running_stats': bool(
            model.get('freeze_bn_running_stats', False)),
        'freeze_bn_affine': bool(model.get('freeze_bn_affine', False)),
        'freeze_bn_exclude_prefixes': ','.join(
            model.get('freeze_bn_exclude_prefixes', ())),
        'optimizer_lr': float(optimizer.lr),
        'warmup_end': warmup_end,
        'accumulative_counts': int(
            cfg.optim_wrapper.get('accumulative_counts', 1)),
        'train_batch_size': int(cfg.train_dataloader.batch_size),
        'val_batch_size': int(cfg.val_dataloader.batch_size),
        'max_epochs': cfg.train_cfg.get('max_epochs'),
    }


def check_corrected_microbatch_protocol(cfg, summary):
    if not summary['freeze_bn_running_stats']:
        return

    checkpoint = summary['load_from']
    if not checkpoint:
        raise ValueError(
            'Corrected micro-batch protocol requires load_from.')
    checkpoint = require_file(checkpoint, 'initialization checkpoint')
    if summary['resume']:
        raise ValueError(
            'Corrected micro-batch protocol requires resume=False.')
    if summary['freeze_bn_affine']:
        raise ValueError(
            'The primary corrected protocol keeps BN affine trainable.')
    if summary['optimizer_lr'] != 2e-6:
        raise ValueError(
            'Corrected micro-batch optimizer LR must be 2e-6, got '
            f'{summary["optimizer_lr"]}.')
    if summary['warmup_end'] != 6000:
        raise ValueError(
            'Corrected micro-batch warmup must end at 6000 micro-steps, '
            f'got {summary["warmup_end"]}.')
    if summary['accumulative_counts'] != 12:
        raise ValueError(
            'Corrected micro-batch accumulation must be 12, got '
            f'{summary["accumulative_counts"]}.')
    if summary['train_batch_size'] != 2 or summary['val_batch_size'] not in (1, 2):
        raise ValueError(
            'Corrected micro-batch protocol requires train batch 2 and '
            'validation batch 1 or 2.')

    branch = cfg.model.get('bridgeqa_branch')
    exclusions = list(
        cfg.model.get('freeze_bn_exclude_prefixes', ()))
    expected_exclusions = ['bridgeqa_branch'] if branch is not None else []
    if exclusions != expected_exclusions:
        raise ValueError(
            'BatchNorm exclusion mismatch: expected '
            f'{expected_exclusions}, got {exclusions}.')
    print(f'[OK] initialization checkpoint size: {checkpoint.stat().st_size} bytes')
    print('[OK] corrected micro-batch protocol contract')


def write_protocol_metadata(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as file:
        for key, value in summary.items():
            file.write(f'{key}={value}\n')
    print(f'[OK] protocol metadata: {path}')


def main():
    args = parse_args()
    imported_root = Path(embodiedqa.__file__).resolve().parents[1]
    if imported_root != PROJECT_ROOT:
        raise RuntimeError(
            'Imported embodiedqa from a different checkout: '
            f'{imported_root}; expected {PROJECT_ROOT}')

    cfg = Config.fromfile(args.config)
    model_cfg = dict(cfg.model)
    model_type = model_cfg.pop('type')
    model_class = MODELS.get(model_type)
    if model_class is None:
        raise RuntimeError(
            f'Model type is not registered: {model_type}')

    signature = inspect.signature(model_class.__init__)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values())
    unexpected = sorted(
        key for key in model_cfg
        if key not in signature.parameters)
    if unexpected and not accepts_kwargs:
        raise TypeError(
            f'{model_class.__name__} does not accept config keys: '
            f'{unexpected}')

    check_data_assets(cfg)
    check_bridge_assets(cfg)
    summary = protocol_summary(cfg)
    check_corrected_microbatch_protocol(cfg, summary)

    source_file = Path(inspect.getfile(model_class)).resolve()
    print(f'[OK] project root: {PROJECT_ROOT}')
    print(f'[OK] model class: {model_class.__name__}')
    print(f'[OK] model source: {source_file}')
    print('[OK] model constructor accepts all config keys')
    for key, value in summary.items():
        print(f'{key}={value}')
    if args.metadata_out:
        write_protocol_metadata(args.metadata_out, summary)
    print('Training runtime preflight passed.')


if __name__ == '__main__':
    main()
