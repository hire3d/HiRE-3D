"""Verify the formal SCAN-07 evaluation of the A4 best checkpoint."""

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
METRIC_PATTERN = re.compile(
    rf'((?:EM@(?:1|10))(?:_(?:hire|bridge))?):\s*({NUMBER})')
FATAL_PATTERN = re.compile(
    r'Traceback \(most recent call last\)|CUDA out of memory|RuntimeError:'
    r'|(?:^|[\s:=,])(nan|inf)(?:$|[\s,])',
    re.IGNORECASE | re.MULTILINE)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    'fused': ('test_results.json', ''),
    'hire': ('test_results_hire.json', '_hire'),
    'bridge': ('test_results_bridge.json', '_bridge'),
}
REQUIRED_METRICS = tuple(
    f'EM@{k}{suffix}'
    for suffix in ('', '_hire', '_bridge')
    for k in (1, 10))
CANONICAL_CONFIG_NAMES = {
    'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2.py',
    'mv-scanqa-pointnetpp-swin-sbert-bridgeqa-corrected-batch2-'
    'eval-batch1.py',
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--expected-config-sha256', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--expected-checkpoint-sha256', required=True)
    parser.add_argument('--reference-summary', required=True)
    parser.add_argument('--qa-file', required=True)
    parser.add_argument('--expected-count', type=int, default=4675)
    parser.add_argument('--expected-best-epoch', type=int, default=4)
    parser.add_argument('--max-absolute-delta', type=float, default=0.001)
    return parser.parse_args()


def resolve_project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_nonempty(path, label):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'Missing or empty {label}: {path}')
    return path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path, label):
    try:
        with path.open('r', encoding='utf-8') as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f'Invalid {label}: {path}') from error


def require_equal(label, actual, expected):
    if actual != expected:
        raise RuntimeError(f'{label}: {actual!r} != {expected!r}.')


def unwrap_dataset(dataset):
    while isinstance(dataset, dict) and 'dataset' in dataset:
        dataset = dataset['dataset']
    return dataset


def validate_config_contract(path):
    if path.name not in CANONICAL_CONFIG_NAMES:
        raise RuntimeError(
            'SCAN-07 must use the canonical corrected A4 config or its '
            f'eval-batch1 fallback, got {path.name}.')
    try:
        from mmengine.config import Config
    except ImportError as error:
        raise RuntimeError(
            'MMEngine is required to validate the A4 config contract.') \
            from error

    cfg = Config.fromfile(str(path))
    model = cfg.model
    branch = model.get('bridgeqa_branch')
    if not isinstance(branch, dict):
        raise RuntimeError('A4 config has no bridgeqa_branch.')
    require_equal('A4 answer classes', branch.get('num_answers'), 11510)
    require_equal('A4 decoder k_test', branch.get('k_test'), 256)
    require_equal(
        'A4 score fusion weight', branch.get('score_fusion_weight'), 0.5)
    require_equal(
        'A4 score fusion mode', branch.get('score_fusion_mode'),
        'confidence')
    require_equal(
        'A4 confidence floor', branch.get('confidence_floor'), 0.05)
    require_equal(
        'A4 retrieval prior weight',
        model.get('bridge_view_score_prior_weight'), 1.0)
    require_equal(
        'HiRE answer classes', model.get('qa_head', {}).get('num_classes'),
        11510)

    suffixes = list(cfg.val_evaluator.get('extra_pred_scores_suffix', ()))
    require_equal('A4 validation score variants', suffixes,
                  ['_hire', '_bridge'])
    dataset = unwrap_dataset(cfg.val_dataloader.dataset)
    require_equal(
        'A4 validation bridge image contract',
        dataset.get('preserve_bridge_img'), True)
    view_map = str(dataset.get('view_map_file', ''))
    if not view_map.endswith('scanqa_i2t_hire_val.pkl'):
        raise RuntimeError(
            f'A4 validation mapping is not the frozen val mapping: {view_map}')
    answer_vocab = str(dataset.get('answer_vocab_file', ''))
    if not answer_vocab.endswith('scanqa_answer_vocab_train_val.json'):
        raise RuntimeError(
            'A4 validation answer vocabulary is not the canonical ordered '
            f'11,510-item vocabulary: {answer_vocab}')
    return {
        'config_name': path.name,
        'num_answers': 11510,
        'k_test': 256,
        'score_fusion_weight': 0.5,
        'score_fusion_mode': 'confidence',
        'view_map_file': view_map,
        'answer_vocab_file': answer_vocab,
        'val_batch_size': cfg.val_dataloader.batch_size,
    }


def load_question_ids(path, expected_count):
    payload = load_json(path, 'ScanQA validation questions')
    records = (
        payload.get('questions') if isinstance(payload, dict) else payload)
    if not isinstance(records, list):
        raise TypeError('ScanQA validation questions must be a JSON list.')
    ids = [str(record.get('question_id', '')) for record in records]
    if len(ids) != expected_count:
        raise RuntimeError(
            f'Question count is {len(ids)}, expected {expected_count}.')
    if any(not question_id for question_id in ids):
        raise RuntimeError('ScanQA validation data has an empty question_id.')
    if len(ids) != len(set(ids)):
        raise RuntimeError(
            'ScanQA validation data has duplicate question IDs.')
    return ids


def validate_prediction_records(payload, expected_ids, label):
    if not isinstance(payload, list):
        raise TypeError(f'{label} predictions must be a JSON list.')
    if len(payload) != len(expected_ids):
        raise RuntimeError(
            f'{label} prediction count is {len(payload)}, expected '
            f'{len(expected_ids)}.')

    question_ids = []
    for index, record in enumerate(payload):
        if not isinstance(record, dict):
            raise TypeError(f'{label} prediction {index} is not a dictionary.')
        question_id = str(record.get('question_id', ''))
        answers = record.get('answer_top10')
        gt_answers = record.get('gt_answer')
        if not question_id:
            raise RuntimeError(f'{label} prediction {index} has no ID.')
        if (not isinstance(answers, list) or len(answers) != 10 or
                not all(isinstance(answer, str) and answer
                        for answer in answers)):
            raise RuntimeError(
                f'{label} prediction {question_id} does not contain 10 '
                'non-empty answer strings.')
        if len(answers) != len(set(answers)):
            raise RuntimeError(
                f'{label} prediction {question_id} has duplicate top-10 '
                'answers.')
        if (not isinstance(gt_answers, list) or not gt_answers or
                not all(isinstance(answer, str) and answer
                        for answer in gt_answers)):
            raise RuntimeError(
                f'{label} prediction {question_id} has invalid gt_answer.')
        question_ids.append(question_id)

    if len(question_ids) != len(set(question_ids)):
        raise RuntimeError(f'{label} predictions have duplicate IDs.')
    missing = sorted(set(expected_ids) - set(question_ids))
    unexpected = sorted(set(question_ids) - set(expected_ids))
    if missing or unexpected:
        raise RuntimeError(
            f'{label} prediction IDs mismatch: missing={missing[:10]}, '
            f'unexpected={unexpected[:10]}.')
    return question_ids


def compute_em(records):
    hits = {1: 0, 10: 0}
    for record in records:
        gt_answers = set(record['gt_answer'])
        answers = record['answer_top10']
        hits[1] += int(answers[0] in gt_answers)
        hits[10] += int(any(answer in gt_answers for answer in answers))
    count = len(records)
    return {f'EM@{k}': hits[k] / count for k in (1, 10)}


def validate_prediction_variants(work_dir, expected_ids):
    payloads = {}
    ids_by_variant = {}
    paths = {}
    for label, (filename, _) in VARIANTS.items():
        path = require_nonempty(work_dir / filename, f'{label} predictions')
        payload = load_json(path, f'{label} predictions')
        ids = validate_prediction_records(payload, expected_ids, label)
        payloads[label] = payload
        ids_by_variant[label] = ids
        paths[label] = path

    fused_ids = ids_by_variant['fused']
    for label in ('hire', 'bridge'):
        if ids_by_variant[label] != fused_ids:
            raise RuntimeError(
                f'{label} prediction order is not aligned with fused output.')
        for fused, variant in zip(payloads['fused'], payloads[label]):
            for key in ('question', 'scene_id', 'gt_answer'):
                if fused.get(key) != variant.get(key):
                    raise RuntimeError(
                        f'{label} metadata mismatch for question '
                        f'{fused["question_id"]}: {key}.')

    metrics = {}
    for label, records in payloads.items():
        suffix = VARIANTS[label][1]
        for name, value in compute_em(records).items():
            metrics[f'{name}{suffix}'] = value
    return payloads, paths, metrics


def validate_diagnostics(path, expected_ids):
    payload = load_json(path, 'fusion diagnostics')
    summary = payload.get('summary') if isinstance(payload, dict) else None
    samples = payload.get('samples') if isinstance(payload, dict) else None
    if not isinstance(summary, dict) or not isinstance(samples, list):
        raise TypeError('Fusion diagnostics must contain summary and samples.')
    if len(samples) != len(expected_ids):
        raise RuntimeError(
            f'Fusion diagnostic count is {len(samples)}, expected '
            f'{len(expected_ids)}.')

    ids = []
    weights = []
    for index, sample in enumerate(samples):
        question_id = str(sample.get('question_id', ''))
        weight = sample.get('bridge_fusion_weight')
        if not question_id:
            raise RuntimeError(f'Fusion diagnostic {index} has no ID.')
        if (not isinstance(weight, (int, float)) or
                not math.isfinite(weight) or not 0.0 <= weight <= 1.0):
            raise RuntimeError(
                f'Invalid fusion weight for {question_id}: {weight}.')
        ids.append(question_id)
        weights.append(float(weight))
    if ids != expected_ids:
        raise RuntimeError(
            'Fusion diagnostic order is not aligned with predictions.')

    values = np.asarray(weights, dtype=np.float64)
    expected_summary = {
        'count': int(values.size),
        'mean': float(values.mean()),
        'std': float(values.std()),
        'min': float(values.min()),
        'p10': float(np.percentile(values, 10)),
        'median': float(np.median(values)),
        'p90': float(np.percentile(values, 90)),
        'max': float(values.max()),
    }
    for name, expected in expected_summary.items():
        actual = summary.get(name)
        tolerance = 0 if name == 'count' else 1e-9
        if (not isinstance(actual, (int, float)) or
                abs(actual - expected) > tolerance):
            raise RuntimeError(
                f'Fusion summary mismatch for {name}: '
                f'{actual} != {expected}.')
    return expected_summary


def read_final_metrics(log_text):
    final_metrics = None
    for line in log_text.splitlines():
        metrics = {
            name: float(value)
            for name, value in METRIC_PATTERN.findall(line)
        }
        if all(name in metrics for name in REQUIRED_METRICS):
            final_metrics = metrics
    if final_metrics is None:
        raise RuntimeError(
            'Evaluation log has no complete fused/HiRE/Bridge EM line.')
    return {name: final_metrics[name] for name in REQUIRED_METRICS}


def load_reference_metrics(path, expected_epoch):
    payload = load_json(path, 'A4 training summary')
    require_equal(
        'A4 reference best EM@1 epoch', payload.get('best_em1_epoch'),
        expected_epoch)
    metrics = payload.get('best_checkpoint_metrics')
    if not isinstance(metrics, dict):
        raise RuntimeError('A4 training summary has no best metrics.')
    missing = [name for name in REQUIRED_METRICS if name not in metrics]
    if missing:
        raise RuntimeError(
            f'A4 training summary is missing metrics: {missing}.')
    return {name: float(metrics[name]) for name in REQUIRED_METRICS}


def validate_metrics(recomputed, logged, reference, tolerance):
    report = {}
    for name in REQUIRED_METRICS:
        values = {
            'recomputed': recomputed[name],
            'logged': logged[name],
            'reference': reference[name],
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError(
                f'{name} contains a non-finite value: {values}.')
        log_delta = abs(values['recomputed'] - values['logged'])
        reference_delta = abs(values['recomputed'] - values['reference'])
        if log_delta > 0.00011:
            raise RuntimeError(
                f'{name} recomputed/log delta {log_delta:.6f} exceeds '
                'the four-decimal logging tolerance.')
        if reference_delta > tolerance:
            raise RuntimeError(
                f'{name} recomputed/reference delta '
                f'{reference_delta:.6f} exceeds {tolerance:.6f}.')
        values['absolute_delta_from_log'] = log_delta
        values['absolute_delta_from_reference'] = reference_delta
        report[name] = values
    return report


def write_json(path, payload):
    with path.open('w', encoding='utf-8', newline='\n') as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write('\n')


def main():
    args = parse_args()
    if args.expected_count < 1 or args.expected_best_epoch < 1:
        raise ValueError('Expected counts and epochs must be positive.')
    if args.max_absolute_delta < 0:
        raise ValueError('--max-absolute-delta must be non-negative.')
    expected_checkpoint_hash = args.expected_checkpoint_sha256.lower()
    expected_config_hash = args.expected_config_sha256.lower()
    for name, value in (
            ('--expected-config-sha256', expected_config_hash),
            ('--expected-checkpoint-sha256', expected_checkpoint_hash)):
        if not re.fullmatch(r'[0-9a-f]{64}', value):
            raise ValueError(f'{name} must be 64 hex digits.')

    work_dir = resolve_project_path(args.work_dir)
    config = require_nonempty(
        resolve_project_path(args.config), 'evaluation config')
    checkpoint = require_nonempty(
        resolve_project_path(args.checkpoint), 'A4 checkpoint')
    reference_summary = require_nonempty(
        resolve_project_path(args.reference_summary), 'A4 training summary')
    qa_file = require_nonempty(
        resolve_project_path(args.qa_file), 'ScanQA validation questions')
    log_path = require_nonempty(
        PROJECT_ROOT / 'logs' / 'nohup' / f'{args.job}.log',
        'evaluation log')
    exit_path = require_nonempty(
        PROJECT_ROOT / 'logs' / 'nohup' / f'{args.job}.exit',
        'evaluation exit status')
    exit_status = exit_path.read_text(encoding='utf-8').strip()
    if exit_status != '0':
        raise RuntimeError(
            f'Evaluation job {args.job} exited with status {exit_status}.')

    log_text = log_path.read_text(encoding='utf-8', errors='replace')
    fatal_match = FATAL_PATTERN.search(log_text)
    if fatal_match:
        raise RuntimeError(
            f'Evaluation log contains a fatal marker: '
            f'{fatal_match.group(0)!r}.')

    config_contract = validate_config_contract(config)
    config_hash = sha256(config)
    if config_hash != expected_config_hash:
        raise RuntimeError(
            'A4 evaluation config SHA-256 mismatch: '
            f'{config_hash} != {expected_config_hash}.')
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != expected_checkpoint_hash:
        raise RuntimeError(
            'A4 checkpoint SHA-256 mismatch: '
            f'{checkpoint_hash} != {expected_checkpoint_hash}.')

    question_ids = load_question_ids(qa_file, args.expected_count)
    payloads, prediction_paths, recomputed = \
        validate_prediction_variants(work_dir, question_ids)
    fused_ids = [str(record['question_id']) for record in payloads['fused']]
    diagnostics_path = require_nonempty(
        work_dir / 'bridge_fusion_diagnostics.json', 'fusion diagnostics')
    fusion_summary = validate_diagnostics(diagnostics_path, fused_ids)
    logged = read_final_metrics(log_text)
    reference = load_reference_metrics(
        reference_summary, args.expected_best_epoch)
    metric_report = validate_metrics(
        recomputed, logged, reference, args.max_absolute_delta)

    artifacts = {
        label: {
            'path': str(path),
            'sha256': sha256(path),
        }
        for label, path in prediction_paths.items()
    }
    artifacts['fusion_diagnostics'] = {
        'path': str(diagnostics_path),
        'sha256': sha256(diagnostics_path),
    }
    summary = {
        'schema_version': 1,
        'status': 'accepted',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'experiment_id': 'SCAN-07',
        'job': args.job,
        'split': 'ScanQA validation',
        'prediction_count': len(fused_ids),
        'config': {
            'path': str(config),
            'sha256': config_hash,
            'expected_sha256': expected_config_hash,
            'contract': config_contract,
        },
        'checkpoint': {
            'path': str(checkpoint),
            'sha256': checkpoint_hash,
            'expected_sha256': expected_checkpoint_hash,
            'source_best_epoch': args.expected_best_epoch,
        },
        'reference_summary': {
            'path': str(reference_summary),
            'sha256': sha256(reference_summary),
        },
        'qa_file': {
            'path': str(qa_file),
            'sha256': sha256(qa_file),
        },
        'max_absolute_delta': args.max_absolute_delta,
        'metrics': metric_report,
        'fusion_weight_summary': fusion_summary,
        'artifacts': artifacts,
        'log': {
            'path': str(log_path),
            'sha256': sha256(log_path),
        },
        'exit_status': 0,
    }
    summary_path = work_dir / 'evaluation_summary.json'
    write_json(summary_path, summary)

    print('[OK] evaluation exit status: 0')
    print(f'[OK] A4 config contract: {config.name}')
    print(f'[OK] A4 config SHA-256: {config_hash}')
    print(f'[OK] A4 checkpoint SHA-256: {checkpoint_hash}')
    print(f'[OK] three-way prediction alignment: {len(fused_ids)}')
    print(
        '[OK] fusion diagnostics: '
        f'count={fusion_summary["count"]}, '
        f'mean={fusion_summary["mean"]:.6f}')
    for name in REQUIRED_METRICS:
        values = metric_report[name]
        print(
            f'[OK] {name}: recomputed={values["recomputed"]:.6f}, '
            f'reference_delta='
            f'{values["absolute_delta_from_reference"]:.6f}')
    print(f'[OK] evaluation summary: {summary_path}')
    print('[OK] SCAN-07 A4 independent evaluation accepted')


if __name__ == '__main__':
    main()
