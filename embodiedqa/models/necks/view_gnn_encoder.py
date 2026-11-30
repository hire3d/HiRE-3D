from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule

from embodiedqa.registry import MODELS

try:
    from torch_geometric.nn import GATv2Conv
except ImportError as exc:
    raise ImportError(
        'ViewGNNEncoder requires torch_geometric. Install the wheel matching '
        'the current PyTorch and CUDA versions before importing this module.'
    ) from exc


@MODELS.register_module()
class ViewGNNEncoder(BaseModule):
    """Encode local geometric and global semantic relations between views."""

    def __init__(self,
                 in_channels: int,
                 hidden_channels: int,
                 text_channels: int = 768,
                 num_gnn_layers: int = 1,
                 k_neighbors: int = 4,
                 num_gat_heads: int = 4,
                 num_sa_heads: int = 8,
                 dropout: float = 0.3,
                 ffn_channels: int = 1024,
                 loss_weight_gnn: float = 0.1,
                 loss_weight_sa: float = 0.1,
                 contrastive_temperature: float = 0.07,
                 text_queue_size: int = 256,
                 camera_pose_key: str = 'depth2img',
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if hidden_channels % num_gat_heads != 0:
            raise ValueError(
                'hidden_channels must be divisible by num_gat_heads, got '
                f'{hidden_channels} and {num_gat_heads}.')
        if hidden_channels % num_sa_heads != 0:
            raise ValueError(
                'hidden_channels must be divisible by num_sa_heads, got '
                f'{hidden_channels} and {num_sa_heads}.')
        if k_neighbors < 1:
            raise ValueError('k_neighbors must be at least 1.')
        if contrastive_temperature <= 0:
            raise ValueError(
                'contrastive_temperature must be greater than zero.')
        if text_queue_size < 0:
            raise ValueError('text_queue_size cannot be negative.')

        self.k = k_neighbors
        self.loss_weight_gnn = loss_weight_gnn
        self.loss_weight_sa = loss_weight_sa
        self.contrastive_temperature = contrastive_temperature
        self.text_queue_size = text_queue_size
        self.camera_pose_key = camera_pose_key
        self.hidden_channels = hidden_channels

        self.gnn_input_proj = nn.Linear(in_channels, hidden_channels)
        self.gnn_convs = nn.ModuleList([
            GATv2Conv(
                hidden_channels,
                hidden_channels // num_gat_heads,
                heads=num_gat_heads,
                dropout=dropout)
            for _ in range(num_gnn_layers)
        ])

        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=num_sa_heads,
            dropout=dropout,
            batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, ffn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, hidden_channels),
            nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.output_proj = nn.Linear(hidden_channels, in_channels)
        self.text_proj = (
            nn.Identity() if text_channels == hidden_channels else
            nn.Linear(text_channels, hidden_channels))

        self.register_buffer(
            'text_queue',
            torch.zeros(text_queue_size, hidden_channels),
            persistent=False)
        self.register_buffer(
            'text_queue_count',
            torch.zeros((), dtype=torch.long),
            persistent=False)
        self.register_buffer(
            'text_queue_ptr',
            torch.zeros((), dtype=torch.long),
            persistent=False)

    @staticmethod
    def camera_centers_from_extrinsics(extrinsics: torch.Tensor) -> torch.Tensor:
        """Convert world-to-camera matrices into camera centers.

        For ``x_cam = R @ x_world + t``, the camera center in world
        coordinates is ``-R.T @ t``.
        """
        if extrinsics.ndim != 3 or extrinsics.shape[-2:] not in (
                (3, 4), (4, 4)):
            raise ValueError(
                'Expected extrinsics with shape (V,3,4) or (V,4,4), got '
                f'{tuple(extrinsics.shape)}.')
        if not torch.isfinite(extrinsics).all():
            raise ValueError('Camera extrinsics contain NaN or Inf.')

        rotation = extrinsics[:, :3, :3]
        translation = extrinsics[:, :3, 3]
        return -torch.bmm(
            rotation.transpose(1, 2), translation.unsqueeze(-1)).squeeze(-1)

    def _camera_centers(self, data_sample, num_views: int, device,
                        dtype) -> torch.Tensor:
        metainfo = data_sample.metainfo
        projection = metainfo.get(self.camera_pose_key)
        if not isinstance(projection, dict) or 'extrinsic' not in projection:
            raise KeyError(
                f'Missing {self.camera_pose_key}.extrinsic in data sample '
                'metainfo; HVE requires real camera poses.')

        raw_extrinsics = projection['extrinsic']
        if isinstance(raw_extrinsics, (list, tuple)):
            raw_extrinsics = np.asarray(raw_extrinsics)
        extrinsics = torch.as_tensor(
            raw_extrinsics, device=device, dtype=dtype)
        if extrinsics.shape[0] != num_views:
            raise ValueError(
                'Camera pose count must match encoded view count, got '
                f'{extrinsics.shape[0]} and {num_views}.')
        return self.camera_centers_from_extrinsics(extrinsics)

    def _build_edge_index(self, centers: torch.Tensor) -> torch.Tensor:
        num_views = centers.shape[0]
        if num_views < 2:
            return torch.empty(
                (2, 0), dtype=torch.long, device=centers.device)

        num_neighbors = min(self.k, num_views - 1)
        distances = torch.cdist(centers, centers)
        neighbors = torch.topk(
            distances,
            k=num_neighbors + 1,
            largest=False,
            dim=1).indices[:, 1:]
        sources = torch.arange(
            num_views, device=centers.device).unsqueeze(1).expand_as(neighbors)
        directed_edges = torch.stack(
            [sources.reshape(-1), neighbors.reshape(-1)], dim=0)
        return torch.unique(
            torch.cat(
                [directed_edges, directed_edges.flip(0)], dim=1),
            dim=1)

    @staticmethod
    def _compute_gnn_loss(gnn_feats: torch.Tensor,
                          coords: torch.Tensor,
                          dist_thresh: float = 0.5) -> torch.Tensor:
        if coords.shape[0] < 2:
            return gnn_feats.sum() * 0.0

        physical_distance = torch.cdist(coords, coords)
        feature_similarity = torch.mm(
            F.normalize(gnn_feats, p=2, dim=1),
            F.normalize(gnn_feats, p=2, dim=1).t())
        positive_mask = (
            (physical_distance < dist_thresh) & (physical_distance > 0))
        negative_mask = physical_distance > (dist_thresh * 2.0)

        terms: List[torch.Tensor] = []
        if positive_mask.any():
            terms.append((1.0 - feature_similarity[positive_mask]).mean())
        if negative_mask.any():
            terms.append(
                F.relu(feature_similarity[negative_mask] - 0.2).mean())
        if not terms:
            return gnn_feats.sum() * 0.0
        return torch.stack(terms).mean()

    def _queued_text_features(self) -> torch.Tensor:
        count = int(self.text_queue_count.item())
        # The queue is updated later in the same forward pass. Matmul saves
        # this value for backward, so it must not share storage with the
        # mutable buffer.
        return self.text_queue[:count].detach().clone()

    @torch.no_grad()
    def _enqueue_text_features(self, text_features: torch.Tensor) -> None:
        if self.text_queue_size <= 0:
            return

        features = text_features.detach()
        if features.shape[0] >= self.text_queue_size:
            self.text_queue.copy_(features[-self.text_queue_size:])
            self.text_queue_count.fill_(self.text_queue_size)
            self.text_queue_ptr.zero_()
            return

        count = features.shape[0]
        pointer = int(self.text_queue_ptr.item())
        first = min(count, self.text_queue_size - pointer)
        self.text_queue[pointer:pointer + first].copy_(features[:first])
        remaining = count - first
        if remaining:
            self.text_queue[:remaining].copy_(features[first:])
        self.text_queue_ptr.fill_((pointer + count) % self.text_queue_size)
        self.text_queue_count.fill_(
            min(self.text_queue_size,
                int(self.text_queue_count.item()) + count))

    def _compute_sa_loss(self,
                         visual_feats: torch.Tensor,
                         text_feats: torch.Tensor) -> torch.Tensor:
        global_visual = visual_feats.max(dim=1).values
        visual_norm = F.normalize(global_visual, p=2, dim=1)
        text_norm = F.normalize(self.text_proj(text_feats), p=2, dim=1)

        current_logits = torch.matmul(
            visual_norm, text_norm.t()) / self.contrastive_temperature
        queued_text = self._queued_text_features()
        if queued_text.numel():
            queue_logits = torch.matmul(
                visual_norm, queued_text.t()) / self.contrastive_temperature
            visual_to_text_logits = torch.cat(
                [current_logits, queue_logits], dim=1)
        else:
            visual_to_text_logits = current_logits

        labels = torch.arange(
            visual_feats.shape[0], device=visual_feats.device)
        visual_to_text_loss = F.cross_entropy(
            visual_to_text_logits, labels)

        if visual_feats.shape[0] > 1:
            text_to_visual_loss = F.cross_entropy(
                current_logits.t(), labels)
        else:
            text_to_visual_loss = 1.0 - (
                visual_norm * text_norm).sum(dim=1).mean()

        self._enqueue_text_features(text_norm)
        return 0.5 * (visual_to_text_loss + text_to_visual_loss)

    def forward(self,
                view_features: torch.Tensor,
                batch_data_samples,
                text_features: torch.Tensor = None):
        """Encode view features and return auxiliary losses while training."""
        batch_size, num_views, _ = view_features.shape
        device = view_features.device
        x_gnn = self.gnn_input_proj(view_features)

        gnn_features = []
        gnn_losses = []
        for index in range(batch_size):
            centers = self._camera_centers(
                batch_data_samples[index],
                num_views,
                device=device,
                dtype=view_features.dtype)
            edge_index = self._build_edge_index(centers)

            current = x_gnn[index]
            for convolution in self.gnn_convs:
                if edge_index.numel():
                    current = current + convolution(current, edge_index)
            current = F.relu(current)
            gnn_features.append(current)
            if self.training and self.loss_weight_gnn:
                gnn_losses.append(self._compute_gnn_loss(current, centers))

        gnn_output = torch.stack(gnn_features)
        normalized = self.norm1(gnn_output)
        attended, _ = self.self_attention(
            normalized, normalized, normalized, need_weights=False)
        self_attended = gnn_output + attended
        output = self_attended + self.ffn(self.norm2(self_attended))

        final_output = view_features + self.output_proj(output)
        if not self.training:
            return final_output

        zero = final_output.sum() * 0.0
        gnn_loss = torch.stack(gnn_losses).mean() if gnn_losses else zero
        if self.loss_weight_sa:
            if text_features is None:
                raise ValueError(
                    'text_features are required when HVE alignment loss is '
                    'enabled.')
            if text_features.ndim != 2 or text_features.shape[0] != batch_size:
                raise ValueError(
                    'Expected text_features with shape (B,C), got '
                    f'{tuple(text_features.shape)}.')
            sa_loss = self._compute_sa_loss(output, text_features)
        else:
            sa_loss = zero

        return final_output, {
            'loss_gnn': gnn_loss * self.loss_weight_gnn,
            'loss_sa': sa_loss * self.loss_weight_sa,
        }
