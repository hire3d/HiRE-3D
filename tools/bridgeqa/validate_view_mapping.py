"""Validate BridgeQA question-view mappings against QA files and images."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mapping', required=True)
    parser.add_argument('--qa-files', nargs='+', required=True)
    parser.add_argument(
        '--views-root',
        nargs='+',
        required=True,
        help='One or more image roots searched in order for each scene.')
    parser.add_argument('--max-topk', type=int, default=20)
    parser.add_argument(
        '--expected-topk',
        type=int,
        help=(
            'Require min(expected_topk, available scene views) references '
            'for every mapped question.'))
    parser.add_argument(
        '--allow-missing',
        action='store_true',
        help='Report missing questions without failing validation.')
    parser.add_argument(
        '--require-manifest',
        action='store_true',
        help=(
            'Require a version-1 generation manifest. When '
            '--expected-topk is set, its topk must match as well.'))
    return parser.parse_args()


def load_records(paths):
    records = []
    seen = set()
    for path in paths:
        with open(path, 'r', encoding='utf-8') as file:
            payload = json.load(file)
        if isinstance(payload, dict) and 'questions' in payload:
            payload = payload['questions']
        if not isinstance(payload, list):
            raise TypeError(
                f'Unsupported QA structure in {path}: expected a list or '
                'a dict containing "questions"')
        for record in payload:
            question_id = str(record['question_id'])
            if question_id in seen:
                raise ValueError(
                    f'Duplicate question_id {question_id} found while '
                    f'loading {path}')
            records.append(record)
            seen.add(question_id)
    return records


def load_mapping(path):
    try:
        mapping = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        mapping = torch.load(path, map_location='cpu')
    if not isinstance(mapping, dict) or 'view' not in mapping:
        raise TypeError('Mapping must contain a "view" dictionary')
    if 'itm_scores' not in mapping:
        raise TypeError('Mapping must contain an "itm_scores" dictionary')
    if not isinstance(mapping['view'], dict):
        raise TypeError('Mapping "view" must be a dictionary')
    if not isinstance(mapping['itm_scores'], dict):
        raise TypeError('Mapping "itm_scores" must be a dictionary')
    return (
        mapping['view'],
        mapping['itm_scores'],
        mapping.get('manifest'))


def file_fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path),
        'size': path.stat().st_size,
        'sha256': digest.hexdigest(),
    }


def scene_image_names(roots, scene_id):
    for root in roots:
        scene_root = Path(root) / scene_id
        paths = sorted(scene_root.glob('*.jpg'))
        if not paths:
            paths = sorted((scene_root / 'color').glob('*.jpg'))
        if paths:
            return {path.name for path in paths}
    return set()


def main():
    args = parse_args()
    if args.max_topk < 1:
        raise ValueError('--max-topk must be at least 1.')
    if args.expected_topk is not None and args.expected_topk < 1:
        raise ValueError('--expected-topk must be at least 1.')
    records = load_records(args.qa_files)
    views, scores, manifest = load_mapping(args.mapping)
    views = {str(key): value for key, value in views.items()}
    scores = {str(key): value for key, value in scores.items()}
    manifest_errors = []
    manifest_qa_summary = 'unchecked'
    manifest_roots_summary = 'unchecked'
    if manifest is None:
        manifest_summary = 'missing'
        if args.require_manifest:
            manifest_errors.append('generation manifest is missing')
    elif not isinstance(manifest, dict):
        manifest_summary = f'invalid type {type(manifest).__name__}'
        manifest_errors.append('generation manifest must be a dictionary')
    else:
        version = manifest.get('version')
        manifest_topk = manifest.get('topk')
        manifest_summary = f'version={version}, topk={manifest_topk}'
        if version != 1:
            manifest_errors.append(
                f'unsupported manifest version: {version}')
        if (args.expected_topk is not None and
                manifest_topk != args.expected_topk):
            manifest_errors.append(
                'manifest topk does not match --expected-topk: '
                f'{manifest_topk} != {args.expected_topk}')
        expected_qa_files = [
            file_fingerprint(path) for path in args.qa_files
        ]
        if manifest.get('qa_files') != expected_qa_files:
            manifest_qa_summary = 'mismatch'
            manifest_errors.append(
                'manifest QA file fingerprints do not match --qa-files')
        else:
            manifest_qa_summary = 'matched'

        expected_roots = [
            str(Path(path).resolve()) for path in args.views_root
        ]
        if manifest.get('views_roots') != expected_roots:
            manifest_roots_summary = 'mismatch'
            manifest_errors.append(
                'manifest view roots do not match --views-root')
        else:
            manifest_roots_summary = 'matched'

    scene_by_question = {
        str(record['question_id']): record['scene_id']
        for record in records
    }
    requested = set(scene_by_question)
    mapped = set(views)
    scored = set(scores)
    missing_questions = sorted(requested - mapped)
    unexpected_questions = sorted(mapped - requested)
    missing_score_keys = sorted(mapped - scored)
    unexpected_score_keys = sorted(scored - mapped)
    errors = list(manifest_errors)

    if missing_questions and not args.allow_missing:
        errors.append(f'{len(missing_questions)} questions are missing')
    if unexpected_questions:
        errors.append(
            f'{len(unexpected_questions)} unexpected questions are present')
    if missing_score_keys:
        errors.append(
            f'{len(missing_score_keys)} mapped questions have no score key')
    if unexpected_score_keys:
        errors.append(
            f'{len(unexpected_score_keys)} score keys have no view mapping')

    missing_images = []
    checked = 0
    image_names_by_scene = {}
    for question_id in sorted(requested & mapped):
        names = list(views[question_id])
        values = list(scores.get(question_id, []))
        if not names:
            errors.append(f'{question_id}: empty view list')
            continue
        if len(names) > args.max_topk:
            errors.append(
                f'{question_id}: {len(names)} views exceed '
                f'--max-topk={args.max_topk}')
        if len(names) != len(values):
            errors.append(
                f'{question_id}: {len(names)} views but '
                f'{len(values)} scores')
            continue
        if len(set(names)) != len(names):
            errors.append(f'{question_id}: duplicate view names')
        numeric_scores = [float(value) for value in values]
        if not all(math.isfinite(value) for value in numeric_scores):
            errors.append(f'{question_id}: non-finite retrieval score')
        if any(left < right for left, right in zip(
                numeric_scores, numeric_scores[1:])):
            errors.append(f'{question_id}: scores are not descending')

        scene_id = scene_by_question[question_id]
        if scene_id not in image_names_by_scene:
            image_names_by_scene[scene_id] = scene_image_names(
                args.views_root, scene_id)
        available_names = image_names_by_scene[scene_id]
        if args.expected_topk is not None:
            expected_count = min(
                args.expected_topk, len(available_names))
            if len(names) != expected_count:
                errors.append(
                    f'{question_id}: expected {expected_count} views, '
                    f'got {len(names)}')
        for name in names:
            checked += 1
            if name not in available_names:
                missing_images.append((question_id, scene_id, name))

    if missing_images:
        errors.append(f'{len(missing_images)} mapped image files are missing')

    coverage = len(requested & mapped) / max(len(requested), 1)
    print(f'Questions: {len(requested)}')
    print(f'Mapped: {len(requested & mapped)}')
    print(f'Coverage: {coverage:.6f}')
    print(f'Checked image references: {checked}')
    print(f'Manifest: {manifest_summary}')
    print(f'Manifest QA files: {manifest_qa_summary}')
    print(f'Manifest view roots: {manifest_roots_summary}')
    print(f'Missing question examples: {missing_questions[:10]}')
    print(f'Missing image examples: {missing_images[:10]}')
    print(f'Missing score-key examples: {missing_score_keys[:10]}')
    print(f'Unexpected score-key examples: {unexpected_score_keys[:10]}')

    if errors:
        raise RuntimeError('Mapping validation failed: ' + '; '.join(
            errors[:20]))
    print('View mapping validation passed.')


if __name__ == '__main__':
    main()
