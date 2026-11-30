from os import path as osp
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from mmengine.fileio import load


def _resolve_path(path: str, data_root: Optional[str] = None) -> str:
    if osp.isabs(path) or data_root is None:
        return path
    return osp.join(data_root, path)


def _load_mapping_file(path: str) -> Any:
    ext = osp.splitext(path)[1].lower()
    if ext in {'.pkl', '.pt', '.pth'}:
        try:
            return torch.load(path, map_location='cpu', weights_only=False)
        except TypeError:
            return torch.load(path, map_location='cpu')
        except Exception:
            return load(path)
    return load(path)


def _as_float_list(values: Optional[Sequence[Any]]) -> Optional[List[float]]:
    if values is None:
        return None
    scores = []
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.item()
        scores.append(float(value))
    return scores


def _normalise_view_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def load_question_view_map(
        view_map_file: Optional[str],
        data_root: Optional[str] = None) -> Tuple[Dict[str, List[str]],
                                                  Dict[str, List[float]]]:
    """Load BridgeQA-style question-to-view mapping.

    Supported files include BridgeQA outputs:
        {"view": {question_id: [view_name, ...]},
         "itm_scores": {question_id: [score, ...]}}

    A plain {question_id: [view_name, ...]} dict is also accepted.
    """
    if view_map_file is None:
        return {}, {}

    view_map_path = _resolve_path(view_map_file, data_root)
    if not osp.exists(view_map_path):
        raise FileNotFoundError(f'View map file not found: {view_map_path}')

    raw_mapping = _load_mapping_file(view_map_path)
    if not isinstance(raw_mapping, dict):
        raise TypeError(
            'Question-view mapping must be a dictionary, got '
            f'{type(raw_mapping).__name__}: {view_map_path}')
    raw_views = raw_mapping.get('view', raw_mapping)
    raw_scores = raw_mapping.get('itm_scores', {})
    if not isinstance(raw_views, dict):
        raise TypeError(
            f'The "view" entry must be a dictionary: {view_map_path}')
    if not isinstance(raw_scores, dict):
        raise TypeError(
            f'The "itm_scores" entry must be a dictionary: {view_map_path}')

    view_map = {
        str(question_id): _normalise_view_list(views)
        for question_id, views in raw_views.items()
    }
    score_map = {}
    for question_id, scores in raw_scores.items():
        normalised_scores = _as_float_list(scores)
        if normalised_scores is not None:
            score_map[str(question_id)] = normalised_scores

    return view_map, score_map
