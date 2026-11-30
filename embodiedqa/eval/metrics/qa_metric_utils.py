import json
import os
from typing import Dict, Optional, Sequence

import numpy as np


def build_prediction_records(annotations: Sequence[dict],
                             preds: Sequence[dict],
                             answer_candidates: Sequence[str],
                             score_key: str,
                             include_gt: bool,
                             scene_key: Optional[str] = None):
    """Convert one score variant into the repository's top-10 JSON format."""
    if len(annotations) != len(preds):
        raise ValueError(
            'Annotation/prediction length mismatch: '
            f'{len(annotations)} != {len(preds)}.')
    if not answer_candidates:
        raise ValueError('Metric dataset_meta has no answer candidates.')

    records = []
    for annotation, pred in zip(annotations, preds):
        if score_key not in pred:
            raise KeyError(f'Missing prediction score field: {score_key}')
        scores = pred[score_key]
        if scores.ndim != 1 or scores.numel() != len(answer_candidates):
            raise ValueError(
                f'{score_key} must have shape ({len(answer_candidates)},), '
                f'got {tuple(scores.shape)}.')
        if not bool(scores.isfinite().all().item()):
            raise FloatingPointError(f'{score_key} contains NaN or Inf.')

        top_indices = scores.argsort(
            dim=-1, descending=True)[:min(10, scores.numel())].tolist()
        record = dict(
            question=annotation['question'],
            question_id=annotation['question_id'],
            answer_top10=[answer_candidates[index]
                          for index in top_indices])
        if scene_key is not None:
            record['scene_id'] = str(annotation[scene_key]).split('/')[-1]
        if include_gt:
            labels = np.asarray(annotation['gt_answer_labels']).reshape(-1)
            if labels.size != len(answer_candidates):
                raise ValueError(
                    'Ground-truth answer label size does not match the '
                    f'vocabulary: {labels.size} != '
                    f'{len(answer_candidates)}.')
            gt_indices = np.flatnonzero(labels == 1).tolist()
            record['gt_answer'] = [answer_candidates[index]
                                   for index in gt_indices]
        records.append(record)
    return records


def write_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    temporary_path = f'{path}.tmp'
    with open(temporary_path, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)
    os.replace(temporary_path, path)


def fusion_weight_diagnostics(annotations: Sequence[dict],
                              preds: Sequence[dict],
                              weight_key: str) -> Dict:
    """Build aggregate and per-question diagnostics for dynamic score fusion."""
    if len(annotations) != len(preds):
        raise ValueError(
            'Annotation/prediction length mismatch: '
            f'{len(annotations)} != {len(preds)}.')
    weights = []
    samples = []
    for annotation, pred in zip(annotations, preds):
        if weight_key not in pred:
            raise KeyError(f'Missing fusion weight field: {weight_key}')
        weight = float(pred[weight_key])
        if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(
                f'{weight_key} must be finite and in [0, 1], got {weight}.')
        weights.append(weight)
        sample = dict(
            question_id=annotation['question_id'],
            question=annotation['question'],
            bridge_fusion_weight=weight)
        if 'scan_id' in annotation:
            sample['scene_id'] = str(annotation['scan_id']).split('/')[-1]
        samples.append(sample)

    values = np.asarray(weights, dtype=np.float64)
    summary = dict(
        count=int(values.size),
        mean=float(values.mean()),
        std=float(values.std()),
        min=float(values.min()),
        p10=float(np.percentile(values, 10)),
        median=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
        max=float(values.max()))
    return dict(summary=summary, samples=samples)
