"""Check BridgeQA integration dependencies, assets, mappings, and config."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import torch
from mmengine.config import Config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--root',
        default=os.getenv('HIRE_ROOT', str(PROJECT_ROOT)))
    parser.add_argument(
        '--config',
        default=(
            'configs/scanqa/'
            'mv-scanqa-pointnetpp-swin-sbert-bridgeqa.py'))
    parser.add_argument(
        '--allow-missing-mappings',
        action='store_true')
    parser.add_argument(
        '--require-declarations',
        action='store_true',
        help='Require the optional ScanQA declaration file.')
    return parser.parse_args()


def load_mapping(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    os.environ['HIRE_ROOT'] = str(root)
    errors = []

    modules = (
        'timm',
        'fairscale',
        'torch_geometric',
        'embodiedqa.models.bridgeqa.branch',
        'embodiedqa.models.necks.view_gnn_encoder',
    )
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            print(f'[OK] import {module_name}')
        except Exception as error:
            errors.append(f'import {module_name}: {error}')

    required_files = (
        (root / 'pretrained/bridgeqa/ckpts/'
         'model_base_vqa_capfilt_large.pth', 100 * 1024 * 1024),
        (root / 'pretrained/bridgeqa/ckpts/'
         'model_large_retrieval_coco.pth', 100 * 1024 * 1024),
        (root / 'pretrained/bridgeqa/tokenizer/'
         'bert-base-uncased/vocab.txt', 100 * 1024),
        (root / 'pretrained/bridgeqa/tokenizer/'
         'bert-base-uncased/tokenizer_config.json', 2),
        (root / 'data/bridgeqa/precomputed/'
         'scanqa_answer_vocab_train_val.json', 100 * 1024),
    )
    for path, minimum_size in required_files:
        if path.is_file() and path.stat().st_size >= minimum_size:
            print(f'[OK] {path}')
        else:
            errors.append(
                f'missing, truncated, or implausibly small file: {path}')

    declaration_path = (root / 'data/bridgeqa/precomputed' /
                        'scanqa_declaration.json')
    if not declaration_path.is_file():
        if args.require_declarations:
            errors.append(f'missing ScanQA declaration: {declaration_path}')
        else:
            print('[SKIP] optional ScanQA declaration file')
    else:
        try:
            with declaration_path.open('r', encoding='utf-8') as file:
                declarations = json.load(file)
            if (not isinstance(declarations, dict) or
                    len(declarations) != 41363 or
                    not all(isinstance(value, str)
                            for value in declarations.values())):
                errors.append(
                    'ScanQA declaration must contain 41,363 text entries.')
            else:
                print('[OK] ScanQA declaration: 41363 text entries')
        except Exception as error:
            errors.append(f'invalid ScanQA declaration: {error}')

    vocab_path = required_files[-1][0]
    vocab = []
    if vocab_path.is_file():
        with vocab_path.open('r', encoding='utf-8') as file:
            vocab = json.load(file)
        if (not isinstance(vocab, list) or
                len(vocab) != 11510 or
                len(vocab) != len(set(vocab))):
            errors.append(
                'ScanQA Bridge vocabulary must contain 11,510 unique items.')
        else:
            print('[OK] ScanQA answer vocabulary: 11510 unique items')

    mapping_names = {
        'scanqa_i2t_hire_train.pkl': 25563,
        'scanqa_i2t_hire_val.pkl': 4675,
        'scanqa_i2t_hire_test.pkl': 11125,
    }
    for name, expected_questions in mapping_names.items():
        path = root / 'data/bridgeqa/precomputed' / name
        if not path.is_file():
            message = f'missing mapping: {path}'
            if args.allow_missing_mappings:
                print(f'[SKIP] {message}')
            else:
                errors.append(message)
            continue
        mapping = load_mapping(path)
        if (not isinstance(mapping, dict) or
                not isinstance(mapping.get('view'), dict) or
                not isinstance(mapping.get('itm_scores'), dict)):
            errors.append(f'invalid mapping structure: {path}')
        elif set(mapping['view']) != set(mapping['itm_scores']):
            errors.append(f'view/score key mismatch: {path}')
        else:
            if len(mapping['view']) != expected_questions:
                errors.append(
                    f'{name} must contain {expected_questions} questions, '
                    f'got {len(mapping["view"])}.')
            manifest = mapping.get('manifest')
            if not isinstance(manifest, dict):
                message = f'missing generation manifest: {path}'
                if args.allow_missing_mappings:
                    print(f'[WARN] {message}')
                else:
                    errors.append(message)
            elif manifest.get('version') != 1:
                errors.append(
                    f'unsupported mapping manifest version: {path}')
            elif manifest.get('topk') != 20:
                errors.append(
                    f'mapping manifest does not declare topk=20: {path}')
            print(
                f'[OK] {name}: {len(mapping["view"])} questions')

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    try:
        cfg = Config.fromfile(config_path)
        model = cfg.model
        model_answers = model.qa_head.num_classes
        bridge_answers = model.bridgeqa_branch.num_answers
        if model_answers != 11510 or bridge_answers != 11510:
            errors.append(
                'Config answer dimensions must both be 11510, got '
                f'{model_answers} and {bridge_answers}.')
        else:
            print('[OK] HiRE and Bridge answer dimensions: 11510')
        if cfg.get('bridge_selected_view_topk') != 20:
            errors.append(
                'Bridge-selected views must feed all 20 HiRE view slots.')
        else:
            print('[OK] Bridge view selection top-k: 20')
        if model.bridgeqa_branch.answer_vocab_file != str(vocab_path):
            errors.append(
                'Bridge branch answer_vocab_file does not resolve to the '
                'canonical vocabulary.')
        else:
            print('[OK] Bridge branch uses canonical answer vocabulary')
        if model.bridgeqa_branch.decoder_loss_weight != 3.0:
            errors.append(
                'Bridge decoder_loss_weight must match the released '
                'BridgeQA recipe value 3.0.')
        else:
            print('[OK] Bridge decoder loss weight: 3.0')
    except Exception as error:
        errors.append(f'config load/check failed: {error}')

    if errors:
        print('\nIntegration check failures:')
        for error in errors:
            print(f'- {error}')
        raise SystemExit(1)
    print('\nBridgeQA integration check passed.')


if __name__ == '__main__':
    main()
