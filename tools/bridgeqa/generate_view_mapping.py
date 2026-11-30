"""Generate BridgeQA question-view mappings without loading all scenes.

This is the HiRE-3D replacement for BridgeQA's
``eval_scene_best_views.py``. It keeps only one scene's image tensors in
flight, so full ScanNet frame folders do not require hundreds of GB of RAM.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embodiedqa.models.bridgeqa.blip_itm import build_blip_itm


BLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
BLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class SceneImageDataset(Dataset):

    def __init__(self, paths, image_size=384):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(BLIP_MEAN, BLIP_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert('RGB')
        return self.transform(image)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa-files', nargs='+', required=True)
    parser.add_argument(
        '--views-root',
        nargs='+',
        required=True,
        help=(
            'One or more image roots searched in order for each scene. '
            'Multiple roots are required when QA files span ScanNet '
            'annotated and hidden-test scenes.'))
    parser.add_argument('--declarations')
    parser.add_argument('--output', required=True)
    parser.add_argument('--retrieval-checkpoint', required=True)
    parser.add_argument(
        '--tokenizer-name-or-path', default='bert-base-uncased')
    parser.add_argument('--topk', type=int, default=20)
    parser.add_argument('--image-batch-size', type=int, default=32)
    parser.add_argument('--text-batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--save-every', type=int, default=25)
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Continue from an existing output mapping.')
    parser.add_argument(
        '--allow-legacy-resume',
        action='store_true',
        help='Resume a mapping created before manifests were introduced.')
    parser.add_argument(
        '--allow-manifest-mismatch',
        action='store_true',
        help='Resume despite changed semantic generation settings.')
    return parser.parse_args()


def load_questions(qa_files, declarations_file=None):
    declarations = None
    if declarations_file:
        with open(declarations_file, 'r', encoding='utf-8') as file:
            declarations = json.load(file)

    grouped = defaultdict(list)
    seen_question_ids = set()
    for qa_file in qa_files:
        with open(qa_file, 'r', encoding='utf-8') as file:
            payload = json.load(file)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict) and 'questions' in payload:
            records = payload['questions']
        else:
            raise TypeError(
                f'Unsupported question JSON structure in {qa_file}: '
                'expected a list or a dict containing "questions"')
        for record in records:
            question_id = str(record['question_id'])
            if question_id in seen_question_ids:
                raise ValueError(
                    f'Duplicate question_id {question_id} found while '
                    f'loading {qa_file}')
            seen_question_ids.add(question_id)
            if declarations is not None:
                if question_id not in declarations:
                    raise KeyError(
                        f'Declaration missing for question {question_id}')
                text = declarations[question_id]
            else:
                # SQA3D uses the situation as part of the language input.
                text = ' '.join(filter(None, [
                    record.get('situation', '').strip(),
                    record['question'].strip(),
                ]))
            grouped[record['scene_id']].append((question_id, text))
    return grouped


def scene_images(views_roots, scene_id):
    for views_root in views_roots:
        scene_root = Path(views_root) / scene_id
        paths = sorted(scene_root.glob('*.jpg'))
        if not paths:
            paths = sorted((scene_root / 'color').glob('*.jpg'))
        if paths:
            return paths
    return []


def _file_fingerprint(path, include_hash=True):
    path = Path(path).resolve()
    stat = path.stat()
    fingerprint = {
        'path': str(path),
        'size': stat.st_size,
    }
    if include_hash:
        digest = hashlib.sha256()
        with path.open('rb') as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b''):
                digest.update(chunk)
        fingerprint['sha256'] = digest.hexdigest()
    return fingerprint


def build_manifest(args):
    return {
        'version': 1,
        'qa_files': [
            _file_fingerprint(path) for path in args.qa_files
        ],
        'declarations': (
            _file_fingerprint(args.declarations)
            if args.declarations else None),
        'views_roots': [
            str(Path(path).resolve()) for path in args.views_root
        ],
        # Hashing a multi-GB checkpoint on every resume is unnecessary.
        'retrieval_checkpoint': _file_fingerprint(
            args.retrieval_checkpoint, include_hash=False),
        'tokenizer_name_or_path': str(
            Path(args.tokenizer_name_or_path).resolve()
            if Path(args.tokenizer_name_or_path).exists()
            else args.tokenizer_name_or_path),
        'topk': args.topk,
        'image_size': 384,
        'vit': 'large',
    }


def save_mapping(output, view_map, score_map, manifest):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'view': dict(view_map),
        'itm_scores': dict(score_map),
        'manifest': manifest,
    }
    temporary = output.with_name(
        f'.{output.name}.{os.getpid()}.tmp')
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def load_existing_mapping(output):
    output = Path(output)
    if not output.is_file():
        return {}, {}, None
    try:
        raw = torch.load(output, map_location='cpu', weights_only=False)
    except TypeError:
        raw = torch.load(output, map_location='cpu')
    if not isinstance(raw, dict) or 'view' not in raw:
        raise TypeError(
            f'Cannot resume from {output}: expected a mapping containing '
            'the "view" key')
    views = {
        str(question_id): list(names)
        for question_id, names in raw['view'].items()
    }
    scores = {
        str(question_id): [float(value) for value in values]
        for question_id, values in raw.get('itm_scores', {}).items()
    }
    return views, scores, raw.get('manifest')


def main():
    args = parse_args()
    if args.topk < 1:
        raise ValueError('--topk must be at least 1.')
    if args.image_batch_size < 1 or args.text_batch_size < 1:
        raise ValueError('Image and text batch sizes must be at least 1.')
    if args.num_workers < 0:
        raise ValueError('--num-workers cannot be negative.')
    device = torch.device(args.device)
    questions_by_scene = load_questions(
        args.qa_files, args.declarations)
    manifest = build_manifest(args)

    target_question_ids = {
        question_id
        for questions in questions_by_scene.values()
        for question_id, _ in questions
    }
    if args.resume:
        output_exists = Path(args.output).is_file()
        view_map, score_map, existing_manifest = load_existing_mapping(
            args.output)
        if (output_exists and existing_manifest is None and
                not args.allow_legacy_resume):
            raise ValueError(
                'Existing output has no generation manifest. Re-run without '
                '--resume or pass --allow-legacy-resume after manually '
                'verifying its inputs.')
        if existing_manifest is not None and existing_manifest != manifest:
            if not args.allow_manifest_mismatch:
                raise ValueError(
                    'Existing mapping manifest differs from the requested '
                    'generation settings. Use a new output path or '
                    'explicitly pass --allow-manifest-mismatch.')
            manifest = dict(manifest)
            manifest['resume_override'] = {
                'existing_manifest': existing_manifest,
                'warning': (
                    'This mapping may combine records generated with '
                    'different settings.'),
            }
        unexpected = set(view_map) - target_question_ids
        if unexpected:
            raise ValueError(
                f'Existing output contains {len(unexpected)} question IDs '
                'that are not present in the requested QA files. Use a '
                'different output path or remove --resume.')
        unexpected_scores = set(score_map) - target_question_ids
        if unexpected_scores:
            raise ValueError(
                f'Existing output contains {len(unexpected_scores)} score '
                'keys that are not present in the requested QA files.')
        print(f'Resuming with {len(view_map)} existing question mappings')
    else:
        view_map = {}
        score_map = {}

    initial_count = len(view_map)
    incomplete_question_ids = set()
    for scene_id, scene_questions in questions_by_scene.items():
        available_images = scene_images(args.views_root, scene_id)
        available_names = {path.name for path in available_images}
        expected_count = min(args.topk, len(available_images))
        for question_id, _ in scene_questions:
            names = view_map.get(question_id, [])
            scores = score_map.get(question_id, [])
            if (expected_count == 0 or
                    len(names) != expected_count or
                    len(scores) != expected_count or
                    len(set(names)) != len(names) or
                    not set(names).issubset(available_names) or
                    not all(math.isfinite(score) for score in scores) or
                    any(left < right for left, right in zip(
                        scores, scores[1:]))):
                incomplete_question_ids.add(question_id)

    if not incomplete_question_ids:
        save_mapping(args.output, view_map, score_map, manifest)
        print(
            f'All {len(target_question_ids)} requested questions were '
            'already mapped; validated and saved the generation manifest.')
        return

    model = build_blip_itm(
        pretrained=args.retrieval_checkpoint,
        image_size=384,
        vit='large',
        tokenizer_name_or_path=args.tokenizer_name_or_path)
    model = model.eval().to(device)

    processed_scenes = 0
    scenes = sorted(questions_by_scene)
    for scene_id in tqdm(scenes, desc='scenes'):
        scene_questions = [
            item for item in questions_by_scene[scene_id]
            if item[0] in incomplete_question_ids
        ]
        if not scene_questions:
            continue

        image_paths = scene_images(args.views_root, scene_id)
        if not image_paths:
            print(f'Warning: no JPG views found for {scene_id}')
            continue

        image_loader = DataLoader(
            SceneImageDataset(image_paths),
            batch_size=args.image_batch_size,
            num_workers=args.num_workers,
            pin_memory=device.type == 'cuda',
            shuffle=False)
        image_features = []
        with torch.inference_mode():
            for images in image_loader:
                image_features.append(
                    model.encode_images(images.to(
                        device, non_blocking=True)))
            image_features = torch.cat(image_features, dim=0)

            for start in range(0, len(scene_questions),
                               args.text_batch_size):
                batch = scene_questions[
                    start:start + args.text_batch_size]
                question_ids, texts = zip(*batch)
                text_features = model.encode_texts(list(texts), device)
                similarities = text_features @ image_features.t()
                topk = min(args.topk, similarities.shape[1])
                scores, indices = similarities.topk(
                    topk, dim=1, largest=True, sorted=True)
                for row, question_id in enumerate(question_ids):
                    selected = indices[row].tolist()
                    view_map[question_id] = [
                        image_paths[index].name for index in selected
                    ]
                    score_map[question_id] = scores[row].float().cpu().tolist()

        processed_scenes += 1
        if args.save_every > 0 and processed_scenes % args.save_every == 0:
            save_mapping(args.output, view_map, score_map, manifest)

    save_mapping(args.output, view_map, score_map, manifest)
    print(
        f'Saved {len(view_map)} question mappings '
        f'({len(view_map) - initial_count} new) from '
        f'{len(scenes)} requested scenes to {args.output}')


if __name__ == '__main__':
    main()
