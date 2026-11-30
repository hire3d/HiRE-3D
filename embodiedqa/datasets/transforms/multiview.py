import os
import re

import numpy as np
import torch
from mmcv.transforms import BaseTransform, Compose

from embodiedqa.registry import TRANSFORMS
from embodiedqa.structures.points import get_points_type


@TRANSFORMS.register_module()
class PreserveRawImage(BaseTransform):
    """Keep an unresized image copy for the BridgeQA BLIP branch."""

    def __init__(self, target_key='bridge_img'):
        self.target_key = target_key

    def transform(self, results: dict) -> dict:
        if 'img' not in results:
            raise KeyError('PreserveRawImage must run after image loading.')
        if not results.get('_preserve_bridge_img', False):
            return results
        results[self.target_key] = results['img'].copy()
        return results


@TRANSFORMS.register_module()
class MultiViewPipeline(BaseTransform):
    """Multiview data processing pipeline.

    The transform steps are as follows:

        1. Select frames.
        2. Re-ororganize the selected data structure.
        3. Apply transforms for each selected frame.
        4. Concatenate data to form a batch.

    Args:
        transforms (list[dict | callable]):
            The transforms to be applied to each select frame.
        n_images (int): Number of frames selected per scene.
        ordered (bool): Whether to put these frames in order.
            Defaults to False.
    """

    def __init__(self,
                 transforms,
                 n_images,
                 ordered=False,
                 selected_view_topk=None):
        super().__init__()
        self.transforms = Compose(transforms)
        self.n_images = n_images
        self.ordered = ordered
        self.selected_view_topk = selected_view_topk

    @staticmethod
    def _view_aliases(view_name):
        view_name = str(view_name).replace('\\', '/')
        basename = os.path.basename(view_name).lower()
        stem = os.path.splitext(basename)[0]
        aliases = {basename, stem}

        for suffix in ('.color', '_color'):
            if stem.endswith(suffix):
                aliases.add(stem[:-len(suffix)])

        digit_groups = re.findall(r'\d+', stem)
        if digit_groups:
            tail_digits = digit_groups[-1]
            aliases.add(tail_digits)
            aliases.add(tail_digits.lstrip('0') or '0')

        return aliases

    def _build_view_index(self, img_paths):
        view_index = {}
        for index, img_path in enumerate(img_paths):
            for alias in self._view_aliases(img_path):
                view_index.setdefault(alias, index)
        return view_index

    def _match_selected_views(self, results):
        selected_names = results.get('selected_view_names')
        if not selected_names:
            return [], {}

        selected_scores = results.get('selected_view_scores')
        view_index = self._build_view_index(results['img_path'])
        topk = self.selected_view_topk or len(selected_names)
        selected_ids = []
        selected_score_map = {}

        for rank, view_name in enumerate(selected_names[:topk]):
            matched_id = None
            for alias in self._view_aliases(view_name):
                if alias in view_index:
                    matched_id = view_index[alias]
                    break
            if matched_id is None or matched_id in selected_ids:
                continue
            selected_ids.append(matched_id)
            if selected_scores is not None and rank < len(selected_scores):
                selected_score_map[matched_id] = float(selected_scores[rank])

        return selected_ids, selected_score_map

    def _select_from_ids(self, candidate_ids, count):
        candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
        if count <= 0 or len(candidate_ids) == 0:
            return np.asarray([], dtype=np.int64)

        replace = count > len(candidate_ids)
        if self.ordered:
            if count == 1:
                if replace:
                    return np.random.choice(candidate_ids, count, replace=True)
                return candidate_ids[:1]
            step = (len(candidate_ids) - 1) // (count - 1)
            if step > 0:
                ids = candidate_ids[::step]
                return ids[:count]
            return np.random.choice(candidate_ids, count, replace=replace)

        return np.random.choice(candidate_ids, count, replace=replace)

    def _select_frame_ids(self, results):
        all_ids = np.arange(len(results['img_path']), dtype=np.int64)
        selected_ids, selected_score_map = self._match_selected_views(results)
        if not selected_ids:
            ids = self._select_from_ids(all_ids, self.n_images)
            results['view_selection_matched'] = 0
            results['view_selection_ids'] = ids.tolist()
            results['view_selection_scores'] = [0.0] * len(ids)
            results['view_selection_score_mask'] = [False] * len(ids)
            return ids

        selected_ids = np.asarray(selected_ids[:self.n_images], dtype=np.int64)
        selected_id_set = set(selected_ids.tolist())
        remaining_ids = [idx for idx in all_ids.tolist()
                         if idx not in selected_id_set]
        fill_count = self.n_images - len(selected_ids)
        fill_ids = self._select_from_ids(remaining_ids, fill_count)
        ids = np.concatenate([selected_ids, fill_ids])

        if len(ids) < self.n_images:
            fallback_count = self.n_images - len(ids)
            fallback_ids = self._select_from_ids(all_ids, fallback_count)
            ids = np.concatenate([ids, fallback_ids])

        results['view_selection_matched'] = len(selected_ids)
        results['view_selection_ids'] = ids.tolist()
        results['view_selection_scores'] = [
            selected_score_map.get(int(idx), 0.0) for idx in ids.tolist()
        ]
        results['view_selection_score_mask'] = [
            int(idx) in selected_score_map for idx in ids.tolist()
        ]
        return ids

    def transform(self, results: dict) -> dict:
        """Transform function.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: output dict after transformation.
        """
        rgb_cam2img = results.get('cam2img')
        imgs = []
        img_paths = []
        depth_imgs = []
        points = []
        intrinsics = []
        extrinsics = []
        bridge_img = None
        bridge_img_path = None
        ids = self._select_frame_ids(results)
        for selected_rank, i in enumerate(ids.tolist()):
            _results = dict()
            _results['_preserve_bridge_img'] = (
                selected_rank == 0 and
                results.get('preserve_bridge_img', False))
            _results['img_path'] = results['img_path'][i]
            if 'depth_img_path' in results:
                _results['depth_img_path'] = results['depth_img_path'][i]
                if isinstance(results['depth_cam2img'], list):
                    _results['depth_cam2img'] = results['depth_cam2img'][i]
                    _results['cam2img'] = results['depth2img']['intrinsic'][i]
                else:
                    _results['depth_cam2img'] = results['depth_cam2img']
                    _results['cam2img'] = results['cam2img']
                _results['depth_shift'] = results['depth_shift']
                _results['depth_offset'] = results.get('depth_offset', 0)
            _results = self.transforms(_results)
            if 'depth_shift' in _results:
                _results.pop('depth_shift')
            if 'depth_offset' in _results:
                _results.pop('depth_offset')
            if 'img' in _results:
                imgs.append(_results['img'])
                img_paths.append(_results['img_path'])
            if 'depth_img' in _results:
                depth_imgs.append(_results['depth_img'])
            if selected_rank == 0 and 'bridge_img' in _results:
                bridge_img = _results['bridge_img']
                bridge_img_path = _results['img_path']
            if 'points' in _results:
                points.append(_results['points'])
            if isinstance(results['depth2img']['intrinsic'], list):
                intrinsics.append(results['depth2img']['intrinsic'][i])
            else:
                intrinsics.append(results['depth2img']['intrinsic'])
            extrinsics.append(results['depth2img']['extrinsic'][i])
        for key in _results.keys():
            if key not in [
                    'img', 'points', 'img_path', 'depth_img', 'bridge_img',
                    '_preserve_bridge_img'
            ]:
                results[key] = _results[key]
        if len(imgs):
            results['img'] = imgs
            results['img_path'] = img_paths
            if 'img_caption' in results:
                results['img_caption'] = [results['img_caption'][i] for i in ids]
        if len(points):
            results['points'] = points
        if len(depth_imgs):
            results['depth_imgs'] = depth_imgs
        if bridge_img is not None:
            results['bridge_img'] = bridge_img
            results['bridge_img_path'] = bridge_img_path
        if 'visible_instance_masks' in results:
            results['visible_instance_masks'] = [
                results['visible_instance_masks'][i] for i in ids
            ]
        if 'visible_occupancy_masks' in results:
            results['visible_occupancy_masks'] = [
                results['visible_occupancy_masks'][i] for i in ids
            ]
        results['depth2img']['intrinsic'] = intrinsics
        results['depth2img']['extrinsic'] = extrinsics
        if rgb_cam2img is not None:
            # RGBD conversion temporarily exposes the depth intrinsic as
            # ``cam2img``. Keep the RGB intrinsic for Swin feature sampling.
            if isinstance(rgb_cam2img, (list, tuple)):
                rgb_cam2img = [rgb_cam2img[index] for index in ids]
            elif getattr(rgb_cam2img, 'ndim', 0) == 3:
                rgb_cam2img = rgb_cam2img[ids]
            results['rgb_cam2img'] = rgb_cam2img

        return results


@TRANSFORMS.register_module()
class AggregateMultiViewPoints(BaseTransform):
    """Aggregate points from each frame together.

    The transform steps are as follows:

        1. Collect points from each frame.
        2. Transform points from ego coordinate to global coordinate.
        3. Concatenate transformed points together.

    Args:
        coord_type (str): The type of output point coordinates.
            Defaults to 'DEPTH', corresponding to the global coordinate system
            in Embodiedqa.
        save_slices (bool): Whether to save point index slices to convert all
            the points into the input for continuous 3D perception,
            corresponding to 1-N frames. Defaults to False.
    """

    def __init__(self,
                 coord_type: str = 'DEPTH',
                 save_slices: bool = False,
                 save_views_points: bool = False,
                 use_clean_global_points: bool = False,
                 use_color: bool = False) -> None:
        super().__init__()
        assert coord_type in ['CAMERA', 'LIDAR', 'DEPTH']
        self.coord_type = coord_type
        self.save_slices = save_slices
        self.save_views_points = save_views_points
        self.use_clean_global_points = use_clean_global_points
        self.use_color = use_color
    def transform(self, results: dict) -> dict:
        # TODO: transforms should use numpy instead of torch
        points = results['points']
        global_points = []
        points_slice_indices = [0]
        for idx in range(len(points)):
            point = points[idx].tensor[..., :3]
            point = torch.cat([point, point.new_ones(point.shape[0], 1)],
                              dim=1)
            global2ego = torch.from_numpy(
                results['depth2img']['extrinsic'][idx]).to(point.device)
            global_point = (torch.linalg.solve(global2ego, point.transpose(
                0, 1))).transpose(0, 1)
            points[idx].tensor[:, :3] = global_point[:, :3]
            global_points.append(points[idx].tensor)
            if self.save_slices:
                points_slice_indices.append(points_slice_indices[-1] +
                                            len(points[idx].tensor))
        if self.save_views_points:
            results['views_points'] = points #views, N, 3/6
        
        points_dim=results['points'][0].points_dim
        attribute_dims=results['points'][0].attribute_dims
        if self.use_clean_global_points:
            points = np.load(results['clean_global_points_file_name'])#x,y,z,r,g,b,nx,ny,nz
            if self.use_color:
                points = torch.from_numpy(points[:,:6])
                points_dim = points.shape[-1]
                if attribute_dims is None:
                    attribute_dims = dict()
                attribute_dims.update(
                    dict(color=[
                        points.shape[1] - 3,
                        points.shape[1] - 2,
                        points.shape[1] - 1,
                    ]))
            else:
                points = torch.from_numpy(points[:,:3])
        else:
            points = torch.cat(global_points)#views*N,3
        
        # a little hard code, to be improved
        points_class = get_points_type(self.coord_type)
        points = points_class(
            points,
            points_dim=points_dim,
            attribute_dims=attribute_dims)
        results['points'] = points

        if self.save_slices:
            results['points_slice_indices'] = points_slice_indices

        return results


@TRANSFORMS.register_module()
class ConstructMultiSweeps(BaseTransform):
    """Construct N multi-view frames to 1-N continuous sweeps."""

    def __init__(self):
        super().__init__()

    def transform(self, results: dict) -> dict:
        points = results['points']
        points_slice_indices = results['points_slice_indices']
        points_slice_indices = results['points_slice_indices']
        cumulated_points = points.tensor[
            points_slice_indices[0]:points_slice_indices[1]]
        batch_points = [cumulated_points]

        gt_bboxes_3d = results['gt_bboxes_3d']
        gt_labels_3d = results['gt_labels_3d']
        batch_gt_bboxes_3d = gt_bboxes_3d
        batch_gt_labels_3d = gt_labels_3d

        if 'visible_instance_masks' in results:
            visible_instance_masks = results['visible_instance_masks']
            visible_instance_ids = []
            for idx in range(len(visible_instance_masks)):
                visible_instance_ids.append(
                    set(
                        np.argwhere(np.array(
                            visible_instance_masks[idx])).flatten()))
            cumulated_ids = set(visible_instance_ids[0])
            indices = np.array(list(cumulated_ids), dtype=np.int32)
            batch_gt_bboxes_3d = [gt_bboxes_3d[indices]]
            batch_gt_labels_3d = [gt_labels_3d[indices]]

        if 'visible_occupancy_masks' in results:
            visible_occupancy_masks = results['visible_occupancy_masks']
            cumulated_masks = visible_occupancy_masks[0]
            batch_gt_occupancy_masks = [visible_occupancy_masks[0]]

        for idx in range(1, len(points_slice_indices) - 1):
            # construct sparse tensor and features
            start = points_slice_indices[idx]
            end = points_slice_indices[idx + 1]
            cumulated_points = torch.cat(
                [cumulated_points, points.tensor[start:end]])
            batch_points.append(cumulated_points)

            if 'visible_instance_masks' in results:
                cumulated_ids = cumulated_ids.union(visible_instance_ids[idx])
                indices = np.array(list(cumulated_ids), dtype=np.int32)
                batch_gt_bboxes_3d.append(gt_bboxes_3d[indices])
                batch_gt_labels_3d.append(gt_labels_3d[indices])

            if 'visible_occupancy_masks' in results:
                cumulated_masks = np.logical_or(cumulated_masks,
                                                visible_occupancy_masks[idx])
                batch_gt_occupancy_masks.append(cumulated_masks)

        results['points'] = batch_points

        if 'visible_instance_masks' in results:
            results['gt_bboxes_3d'] = batch_gt_bboxes_3d
            results['gt_labels_3d'] = batch_gt_labels_3d
            if 'eval_ann_info' in results:
                results['eval_ann_info']['gt_bboxes_3d'] = results[
                    'gt_bboxes_3d']
                results['eval_ann_info']['gt_labels_3d'] = results[
                    'gt_labels_3d']

        if 'visible_occupancy_masks' in results:
            results['gt_occupancy_masks'] = batch_gt_occupancy_masks
            if 'eval_ann_info' in results:
                results['eval_ann_info']['gt_occupancy_masks'] = results[
                    'gt_occupancy_masks']

        return results


@TRANSFORMS.register_module()
class ConstructMultiViewMasks:
    """Construct multi-view masks to only keep visible results.

    Only used for the occupancy prediction task temporarily.
    """

    def __call__(self, results):

        if 'visible_occupancy_masks' in results:
            visible_occupancy_masks = results['visible_occupancy_masks']
            cumulated_masks = visible_occupancy_masks[0]

        for idx in range(1, len(results['img']) - 1):
            if 'visible_occupancy_masks' in results:
                cumulated_masks = np.logical_or(cumulated_masks,
                                                visible_occupancy_masks[idx])

        if 'visible_occupancy_masks' in results:
            results['gt_occupancy_masks'] = cumulated_masks
            if 'eval_ann_info' in results:
                results['eval_ann_info']['gt_occupancy_masks'] = results[
                    'gt_occupancy_masks']

        return results
