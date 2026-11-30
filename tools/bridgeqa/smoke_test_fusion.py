"""Exercise corrected HiRE-3D fusion primitives with synthetic tensors."""

import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embodiedqa.models.framework.vision_fusion import VisionFusion
from embodiedqa.models.layers.fusion_layers.point_fusion import (
    batch_point_sample_in_visible,
    _depth_visibility,
    _normalize_image_coordinates,
    _view_prior_logits,
)
from embodiedqa.models.layers.fusion_layers.unified_fusion_model import MoEFFN


def check_projection():
    x = torch.tensor([[[0.0], [3.0]]])
    y = torch.tensor([[[0.0], [3.0]]])
    grid = _normalize_image_coordinates(
        x, y, height=4, width=4, align_corners=True)
    expected = torch.tensor([[[-1.0, -1.0], [1.0, 1.0]]])
    torch.testing.assert_close(grid, expected)


def check_depth_visibility():
    depth_images = torch.full((1, 4, 4), 2.0)
    coordinates = torch.tensor([[[0.0, 0.0], [3.0, 3.0]]])
    projected_depths = torch.tensor([[1.95, 2.20]])
    visible = _depth_visibility(
        projected_depths,
        coordinates,
        depth_images,
        depth_tolerance=0.05)
    assert visible.tolist() == [[True, False]]


def check_separate_rgb_depth_projection():
    """Ensure RGB sampling and depth occlusion use different intrinsics."""
    rgb_projection = torch.eye(4).unsqueeze(0)
    rgb_projection[0, 0, 0] = 3.0
    depth_projection = torch.eye(4).unsqueeze(0)
    image_features = torch.ones(1, 1, 4, 4)
    points = torch.tensor([[1.0, 0.0, 1.0]])
    depth_images = torch.zeros(1, 4, 4)
    depth_images[0, 0, 1] = 1.0

    sampled, valid, valid_each = batch_point_sample_in_visible(
        img_meta={},
        img_features=image_features,
        points=points,
        proj_mat=rgb_projection,
        depth_proj_mat=depth_projection,
        views_points=None,
        voxel_size=0.01,
        coord_type='DEPTH',
        img_scale_factor=torch.tensor([1.0, 1.0]),
        img_crop_offset=torch.tensor([0.0, 0.0]),
        img_flip=False,
        img_pad_shape=(4, 4),
        img_shape=(4, 4),
        aligned=True,
        return_valid_flag=True,
        depth_images=depth_images,
        depth_tolerance=0.01)
    torch.testing.assert_close(sampled, torch.ones(1, 1))
    assert valid.tolist() == [True]
    assert valid_each.tolist() == [[True]]


def check_sparse_prior():
    logits = _view_prior_logits(
        torch.tensor([0.73, 0.0, 0.0]),
        torch.tensor([True, False, False]),
        num_views=3,
        device='cpu',
        dtype=torch.float32)
    torch.testing.assert_close(
        logits, torch.tensor([1.0, -1.0, -1.0]))


def check_advp_mask():
    torch.manual_seed(0)
    module = VisionFusion(8, 6, 8).eval()
    lidar = torch.randn(2, 4, 8)
    camera_a = torch.randn(2, 4, 6)
    camera_b = torch.randn(2, 4, 6)
    invalid = torch.zeros(2, 4, dtype=torch.bool)
    output_a = module(lidar, camera_a, invalid)
    output_b = module(lidar, camera_b, invalid)
    torch.testing.assert_close(output_a, output_b)


def check_moe_padding():
    torch.manual_seed(0)
    module = MoEFFN(
        embed_dims=8,
        feedforward_channels=16,
        ffn_drop=0.0,
        num_experts=2,
        top_k=1).eval()
    first = torch.randn(1, 2, 8)
    second = first.clone()
    second[:, 1] = 1000.0
    valid_mask = torch.tensor([[True, False]])

    module.set_token_mask(valid_mask)
    output_first = module(first)
    first_usage = module.tokens_per_expert_prob_for_log.clone()
    module.set_token_mask(valid_mask)
    output_second = module(second)
    second_usage = module.tokens_per_expert_prob_for_log.clone()

    torch.testing.assert_close(
        output_first[:, 0], output_second[:, 0])
    torch.testing.assert_close(first_usage, second_usage)


def main():
    check_projection()
    check_depth_visibility()
    check_separate_rgb_depth_projection()
    check_sparse_prior()
    check_advp_mask()
    check_moe_padding()
    print('Fusion primitive smoke test passed.')


if __name__ == '__main__':
    main()
