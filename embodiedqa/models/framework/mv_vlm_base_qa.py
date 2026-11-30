# Copyright (c) OpenRobotLab. All rights reserved.
# Adapted from https://github.com/SamsungLabs/fcaf3d/blob/master/mmdet3d/models/detectors/single_stage_sparse.py # noqa
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import numpy as np
import time
from copy import deepcopy
#from mmengine.registry import MODELS
from embodiedqa.registry import MODELS
from mmengine.model import BaseModel,BaseModule
from mmengine.structures import InstanceData
from mmcv.ops import furthest_point_sample,gather_points
from embodiedqa.models.layers.fusion_layers.point_fusion import (
    batch_point_sample, point_sample, batch_point_sample_in_visible)

from embodiedqa.structures.bbox_3d import get_proj_mat_by_coord_type
from embodiedqa.utils import ConfigType, OptConfigType
from embodiedqa.utils.typing_config import (ForwardResults, InstanceList,
                                              OptSampleList, SampleList)
from .vision_fusion import VisionFusion

#注释的规范
# B: Batch Size - 批次大小，代表一次处理多少个独立的3D场景。12
# N: Number of Points - 点的数量，特指3D点云中的点的数量.40000
# V: Number of Views - 视角数量。20
# C: Channels / Feature Dimension - 通道数或特征维度。1024
# H, W: Height, Width - 特征图或图像的高度和宽度。224 224
# L: Sequence Length - 序列长度，特指Transformer类模型处理的Token序列长度 512
class PositionEmbeddingLearned(BaseModule):
    #为每个3D点学习一个位置编码
    """Absolute pos embedding, learned."""

    def __init__(self, input_channel, embed_dims=768):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Conv1d(input_channel, embed_dims, kernel_size=1),
            nn.BatchNorm1d(embed_dims), nn.ReLU(inplace=True),
            nn.Conv1d(embed_dims, embed_dims, kernel_size=1))

    def forward(self, xyz):
        """Forward pass, xyz is (B, N, 3or6), output (B, N, F)."""
        '''Args:
            xyz (Tensor): 输入的点坐标, 形状 (B, N, 3)。
        
        Returns:
            Tensor: 输出的位置编码, 形状 (B, N, C)。
            '''
        xyz = xyz.transpose(1, 2).contiguous()
        position_embedding = self.position_embedding_head(xyz)
        return position_embedding.transpose(1, 2).contiguous()


@MODELS.register_module()
class MultiViewVLMBase3DQA(BaseModel):
    """MultiViewVLMBase3DQA.

    Args:
        backbone (dict): Config dict of detector's backbone.
        neck (dict, optional): Config dict of neck. Defaults to None.
        bbox_head (dict, optional): Config dict of box head. Defaults to None.
        max_num_entities (int, optional): The maximum number of entities.
            Defaults to 256.
        train_cfg (dict, optional): Config dict of training hyper-parameters.
            Defaults to None.
        test_cfg (dict, optional): Config dict of test hyper-parameters.
            Defaults to None.
        data_preprocessor (dict or ConfigDict, optional): The pre-process
            config of :class:`BaseDataPreprocessor`.  it usually includes,
                ``pad_size_divisor``, ``pad_value``, ``mean`` and ``std``.
        init_cfg (dict or ConfigDict, optional): the config to control the
            initialization. Defaults to None.
    """
    _version = 1

    def __init__(self,
    
                 backbone: ConfigType,
                 backbone_text: ConfigType,
                 backbone_lidar: ConfigType,
                 backbone_fusion: ConfigType,
                 
                 qa_head: ConfigType,
                 intra_view_attention: OptConfigType = None,
                 view_gnn_encoder: OptConfigType = None,
                 target_bbox_head: ConfigType = None,
                 target_cls_head: ConfigType = None,
                 situation_predict_head: ConfigType = None,
                 bridgeqa_branch: OptConfigType = None,
                 bridge_view_score_prior_weight: float = 0.0,
                 voxel_size: float = 0.01,
                 text_max_length: int = 512,
                 vision_num_queries: int = 256,
                 semantic_sampling_ratio: float = 0.5,
                 semantic_sampling_pool_factor: int = 4,
                 freeze_bn_running_stats: bool = False,
                 freeze_bn_affine: bool = False,
                 freeze_bn_exclude_prefixes: Tuple[str, ...] = (),
                 coord_type: str = 'CAMERA',
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 use_2d: bool = True,
                 init_cfg: OptConfigType = None):
        super().__init__(data_preprocessor=data_preprocessor,
                         init_cfg=init_cfg)
        self.backbone_lidar = MODELS.build(backbone_lidar)# 3D点云编码器 (PointNet++)
        self.text_encoder = MODELS.build(backbone_text)# 文本编码器 (SBERT)
        self.tokenizer = self.text_encoder.get_tokenizer()# 2D图像编码器 (Swin Transformer)
        self.use_2d = use_2d


        if view_gnn_encoder is not None:
            self.view_gnn_encoder = MODELS.build(view_gnn_encoder)
        else:
            self.view_gnn_encoder = None




        #MCGR视觉-语言融合骨干网络
        self.fusion_encoder = MODELS.build(backbone_fusion)
        
        # --- 多视角相关模块 (TGMF & ADVP) ---
        if self.use_2d:
            self.backbone = MODELS.build(backbone)
            if intra_view_attention is not None:
                self.intra_view_attention = MODELS.build(intra_view_attention)
            else:
                self.intra_view_attention = None
            #对应TGMF：为文本-图像注意力准备的投影层
            self.text_global_att_proj = nn.Sequential(nn.Linear(self.fusion_encoder.config.hidden_size,self.fusion_encoder.config.hidden_size),
                                                    nn.LayerNorm(self.fusion_encoder.config.hidden_size))
            self.img_att_proj = nn.Sequential( nn.Linear(self.backbone.out_channels[-1],self.fusion_encoder.config.hidden_size),
                                            nn.LayerNorm(self.fusion_encoder.config.hidden_size))
            #对应ADVP：融合3D和2D特征的模块
            self.fusion_map = VisionFusion(self.backbone_lidar.fp_channels[-1][-1],self.backbone.out_channels[-1],self.fusion_encoder.config.hidden_size)
            # 将融合后的视觉特征映射到统一维度
            self.visual_feat_map = nn.Linear(self.fusion_encoder.config.hidden_size,self.fusion_encoder.config.hidden_size)
        else:# 如果不使用2D图像，则只映射3D特征
            self.visual_feat_map = nn.Linear(self.backbone_lidar.fp_channels[-1][-1],self.fusion_encoder.config.hidden_size)
        
        self.text_feat_map = nn.Sequential(nn.Linear(self.text_encoder.config.hidden_size,self.fusion_encoder.config.hidden_size),
                                           nn.LayerNorm(self.fusion_encoder.config.hidden_size)
                                           ) 
        
        self.pos_embedding = PositionEmbeddingLearned(3,self.fusion_encoder.config.hidden_size)
        
        self.fusion_encoder_visual_pre_norm = nn.Sequential(nn.LayerNorm(self.fusion_encoder.config.hidden_size),
                                                            nn.Dropout(self.fusion_encoder.config.hidden_dropout_prob)
                                                            )
        
        # --- MCGR相关：为稀疏/密集特征准备独立的映射和位置编码 ---
        # 这样做是为了让稀疏和密集特征在进入融合模块前有自己独立的参数，互不干扰        
        #dense visual feature
        self.full_visual_feat_map = deepcopy(self.visual_feat_map)
        self.full_pos_embedding = PositionEmbeddingLearned(3,self.fusion_encoder.config.hidden_size)

        
        self.fusion_encoder_full_visual_pre_norm = nn.Sequential(nn.LayerNorm(self.fusion_encoder.config.hidden_size),
                                                        nn.Dropout(self.fusion_encoder.config.hidden_dropout_prob)
                                                        )
        self.text_max_length = text_max_length
        self.vision_num_queries = vision_num_queries
        if not 0.0 <= semantic_sampling_ratio <= 1.0:
            raise ValueError('semantic_sampling_ratio must be in [0, 1].')
        if semantic_sampling_pool_factor < 1:
            raise ValueError(
                'semantic_sampling_pool_factor must be at least 1.')
        self.semantic_sampling_ratio = semantic_sampling_ratio
        self.semantic_sampling_pool_factor = semantic_sampling_pool_factor
        if target_bbox_head is not None:
            self.target_bbox_head = MODELS.build(target_bbox_head)
        if target_cls_head is not None:
            self.target_cls_head = MODELS.build(target_cls_head)
        if situation_predict_head is not None:
            self.situation_predict_head = MODELS.build(situation_predict_head)
        
        self.qa_head = MODELS.build(qa_head)
        self.bridgeqa_branch = (
            MODELS.build(bridgeqa_branch)
            if bridgeqa_branch is not None else None)
        if self.bridgeqa_branch is not None:
            hire_num_answers = self.qa_head.clf_head[-1].out_features
            if hire_num_answers != self.bridgeqa_branch.num_answers:
                raise ValueError(
                    'HiRE QA head and BridgeQA branch must use the same '
                    'answer space, got '
                    f'{hire_num_answers} and '
                    f'{self.bridgeqa_branch.num_answers}.')
        self.bridge_view_score_prior_weight = \
            bridge_view_score_prior_weight

        self.freeze_bn_running_stats = bool(freeze_bn_running_stats)
        self.freeze_bn_affine = bool(freeze_bn_affine)
        self.freeze_bn_exclude_prefixes = tuple(
            freeze_bn_exclude_prefixes or ())
        if any(
                not isinstance(prefix, str) or not prefix
                for prefix in self.freeze_bn_exclude_prefixes):
            raise ValueError(
                'freeze_bn_exclude_prefixes must contain non-empty strings.')
        if self.freeze_bn_affine:
            for _, module in self._iter_policy_batch_norm_modules():
                if module.weight is not None:
                    module.weight.requires_grad_(False)
                if module.bias is not None:
                    module.bias.requires_grad_(False)
        
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.coord_type = coord_type
        self.voxel_size = voxel_size

    def _iter_policy_batch_norm_modules(self):
        """Yield BatchNorm modules controlled by the micro-batch policy."""
        for name, module in self.named_modules():
            if not isinstance(module, nn.modules.batchnorm._BatchNorm):
                continue
            excluded = any(
                name == prefix or name.startswith(f'{prefix}.')
                for prefix in self.freeze_bn_exclude_prefixes)
            if not excluded:
                yield name, module

    def train(self, mode: bool = True):
        """Set training mode while preserving selected BatchNorm statistics."""
        super().train(mode)
        if mode and self.freeze_bn_running_stats:
            for _, module in self._iter_policy_batch_norm_modules():
                module.eval()
        return self

    @property
    def with_backbone(self):
        """Whether the detector has a 2D backbone."""
        return hasattr(self, 'backbone') and self.backbone is not None
    @property
    def with_target_bbox_head(self):
        """Whether the detector has a 2D backbone."""
        return hasattr(self, 'target_bbox_head') and self.target_bbox_head is not None
    @property
    def with_target_cls_head(self):
        """Whether the detector has a 2D backbone."""
        return hasattr(self, 'target_cls_head') and self.target_cls_head is not None
    @property
    def with_situation_predict_head(self):
        """Whether the detector has a 2D backbone."""
        return hasattr(self, 'situation_predict_head') and self.situation_predict_head is not None
    @property
    def with_bridgeqa_branch(self):
        return self.bridgeqa_branch is not None
    def extract_feat(
        self, batch_inputs_dict: Dict[str, Tensor], 
        batch_data_samples: SampleList,
        text_dict: Dict = None
    ) -> Dict[str, List[Tensor]]:
        """Directly extract features from the backbone+neck.

        Args:
            batch_inputs_dict (dict): The model input dict which includes
                'points' keys.

                    - points (list[torch.Tensor]): Point cloud of each sample.

                Returns:
                tuple: (feat_dict, aux_losses)
        """
        # ======================================================================
        # 阶段一：独立的特征提取 (对应图3a中的编码器部分)
        # ======================================================================

        # --- 步骤1：提取纯3D点云特征 ---
        # 从输入数据中获取点云张量
        points = batch_inputs_dict['points']
        stack_points = torch.stack(points)  # 将list of tensors合并成一个大tensor
        # stack_points -> (B, N, 3+C_in), 例如 (12, 40000, 6)use_color=True时, 否则为(12, 40000, 3)
        # 将点云送入3D骨干网络（PointNet++）
        # feat_dict['fp_features'][-1] 对应流程图中的 Zp (原始点云特征)
        feat_dict = self.backbone_lidar(stack_points)
        # feat_dict['fp_features'][-1]: (B=12, C=1024, N=40000)
        # feat_dict['fp_xyz'][-1]: (B=12, N=40000, 3)
        aux_losses = {}
        if not self.use_2d:# 如果不使用2D，直接返回
            return feat_dict, aux_losses
        
        # extract img features for dual vision
        # --- 步骤2：提取多视角2D特征 ---
        # 从输入数据中获取图像张量
        img = batch_inputs_dict['imgs']# (B=12, V=20, C_img=3, H=224, W=224) 
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
        batch_size = img.shape[0]
        img_features = None
        img_global_features = None
        if len(img.shape) > 4:  # (B, V, C_img, H, W)
            img_shape_backup = img.shape
            img = img.reshape([-1] + list(img.shape)[2:])# (B*V=240, C_img=3, H=224, W=224)
            # 将图像送入2D骨干网络（Swin Transformer）
            # img_features[-1] 对应流程图中的 Ui (多视角图像特征图)
            img_features_dict = self.backbone(img)
            # img_features_dict['layer_outputs']: List，每层 (B*V=240, C=1024, H', W')
            # img_features_dict['pooler_output']: (B*V=240, C=1024)
            # 分别获取特征图(img_features)和全局池化特征(img_global_features)
            # img_global_features 是对Ui进行池化后得到的，对应流程图中的 Gi
            #img_features, img_global_features = img_features_dict['layer_outputs'],img_features_dict['pooler_output']

        # =====================================================================
        # 步骤2.1 层次化视角关系编码
        # =====================================================================
        

            # 1. 获取未经池化的图块特征 Ui (B*V, L, C)，例如 (240, 49, 1024)
            patch_features = img_features_dict['raw_output']
            
            # 2. 【视图内注意力】: 使用IntraViewAttention生成“智能摘要”
            if self.intra_view_attention is not None:
                # smart_Gi -> (B*V, C), 例如 (240, 1024)
                smart_Gi = self.intra_view_attention(patch_features)
                temp_global_features = smart_Gi
            else:
                # 如果没有定义新模块，则退回使用原始的池化特征
                temp_global_features = img_features_dict['pooler_output']

            # 3. 将“智能摘要” Gi 恢复批次维度，以供GNN+SA模块使用
            C_global = temp_global_features.shape[-1]
            # reshaped_global_features -> (B, V, C), 例如 (12, 20, 1024)
            reshaped_global_features = temp_global_features.reshape(batch_size, -1, C_global)

            # 4. 【视图间关系建模】: 将“智能摘要”送入您的GNN+SA模块
            if self.view_gnn_encoder is not None:
                # 获取全局文本特征 (B, C), 用于 ViewGNNEncoder 中的 SA Loss
                text_global_feat = None
                if text_dict is not None and 'text_global_token' in text_dict:
                    text_global_feat = text_dict['text_global_token']
                
                # 调用 Encoder，传入 text_features
                gnn_output = self.view_gnn_encoder(
                    reshaped_global_features, 
                    batch_data_samples, 
                    text_features=text_global_feat # 传入文本特征
                )
                
                # 处理返回值：训练时返回 (feats, losses)，测试时只返回 feats
                if isinstance(gnn_output, tuple):
                    enhanced_global_features, gnn_aux_losses = gnn_output
                    if self.training and gnn_aux_losses:
                        aux_losses.update(gnn_aux_losses)# 收集辅助损失
                else:
                    enhanced_global_features = gnn_output
            else:
                enhanced_global_features = reshaped_global_features
            
            # 5. 得到最终的、经过两阶段增强的全局特征
            img_global_features = enhanced_global_features


             # 保持原始特征图的维度，以供后续采样使用
            img_features = [
                img_feat.reshape([batch_size, -1] + list(img_feat.shape)[1:])
                for img_feat in img_features_dict['layer_outputs']
            ]

        else: # 处理没有多视角维度的情况 (虽然在我们的任务中不常见)
            img_features_dict = self.backbone(img)
            img_features, img_global_features = img_features_dict['layer_outputs'], img_features_dict['pooler_output']




        # ======================================================================
        # 阶段二：TGMF - 文本引导的多视角融合 (对应图3b)
        # ======================================================================

        # --- 步骤3：准备用于计算注意力的“引导”特征 ---
        # 从之前提取好的文本特征字典中获取全局文本token        
        text_global_token = text_dict.get('text_global_token', None)# (B=12, C_text=1024)
        # 将全局文本token通过一个线性层进行投影，得到 Gt
        text_global_features_for_att = self.text_global_att_proj(text_global_token)# (B=12, C=1024)
        img_features_for_att = self.img_att_proj(img_global_features)
        final_img_features = img_features[-1]
        img_point_features_for_att = self.img_att_proj(
            final_img_features.permute(0, 1, 3, 4, 2)
        ).permute(0, 1, 4, 2, 3).contiguous()
        attention_channels = img_point_features_for_att.shape[2]
        img_point_features_for_att = (
            img_point_features_for_att *
            text_global_features_for_att[:, None, :, None, None]
        ).sum(dim=2, keepdim=True) / (attention_channels**0.5)

        points_imgfeats = []
        img_feat_valid_flags = []
        # --- 步骤4：执行核心的融合逻辑 (调用外部函数) ---
        # 因为每个样本的相机参数不同，所以需要逐个样本进行处理
        for idx in range(len(batch_img_metas)):
            # ... 获取相机内外参等元信息 ...
            img_meta = batch_img_metas[idx]
            img_scale_factor = (img.new_tensor(img_meta['scale_factor'][:2])
                                if 'scale_factor' in img_meta.keys() else 1)
            img_flip = img_meta['flip'] if 'flip' in img_meta.keys() else False
            img_crop_offset = (img.new_tensor(img_meta['img_crop_offset'])
                               if 'img_crop_offset' in img_meta.keys() else 0)
            proj_mat = get_proj_mat_by_coord_type(img_meta, self.coord_type)# 计算投影矩阵
            assert 'extrinsic' in proj_mat.keys()
            assert 'intrinsic' in proj_mat.keys()
            projection = []
            depth_projection = []
            rgb_intrinsics = img_meta.get('rgb_cam2img')
            # Support different intrinsic matrices for different images
            # if the original intrinsic is only a matrix
            # we will simply copy it to construct the intrinsic matrix list
            # in MultiViewPipeline
            assert isinstance(proj_mat['intrinsic'], list)
            for proj_idx in range(len(proj_mat['extrinsic'])):
                depth_intrinsic = img.new_tensor(
                    proj_mat['intrinsic'][proj_idx])
                if rgb_intrinsics is None:
                    rgb_intrinsic = depth_intrinsic
                elif isinstance(rgb_intrinsics, (list, tuple)):
                    rgb_intrinsic = img.new_tensor(
                        rgb_intrinsics[proj_idx])
                elif getattr(rgb_intrinsics, 'ndim', 0) == 3:
                    rgb_intrinsic = img.new_tensor(
                        rgb_intrinsics[proj_idx])
                else:
                    rgb_intrinsic = img.new_tensor(rgb_intrinsics)
                extrinsic = img.new_tensor(proj_mat['extrinsic'][proj_idx])
                projection.append(rgb_intrinsic @ extrinsic)
                depth_projection.append(depth_intrinsic @ extrinsic)
            proj_mat = torch.stack(projection)# (V=20, 4, 4)
            depth_proj_mat = torch.stack(depth_projection)
            # ----------------------------------------------------------------------
            # 关键的外部函数调用：batch_point_sample_in_visible
            # 这个函数是TGMF流程的“黑匣子”实现，它完成了图3b中的大部分工作。
            # ----------------------------------------------------------------------
            # 这个函数的内部逻辑:
            # 1. Back-project: 根据 proj_mat 将3D点投影到2D图像平面上。
            # 2. Pooling: 在2D特征图上采样这些投影点对应的特征，得到图3b中的 Up。
            # 3. Attention: 利用传入的 Gt 和 Gi 计算注意力权重 h。
            # 4. Weighted Sum: 用权重 h 对采样到的特征 Up 进行加权求和。
                # 输入:
            #   img_features=img_features[-1][idx]: (C=1024, H, W)
            #   points=feat_dict['fp_xyz'][-1][idx]: (N=40000, 3)
            #   text_global_features_for_att[idx]: (C=1024)
            #   img_features_for_att[idx]: (V=20, C=1024)
            # 输出:
            #   points_imgfeat: (N=40000, C=1024)
            #   img_feat_valid_flag: (N=40000,)
            #   img_feat_valid_flag_each: (N=40000, V=20)
            # 输出: points_imgfeat, 这就是图3b中最终输出的 Zi (融合了多视角信息的点特征)
            view_score_prior = img_meta.get('view_selection_scores')
            if view_score_prior is not None:
                view_score_prior = img.new_tensor(view_score_prior)
            view_score_prior_mask = img_meta.get(
                'view_selection_score_mask')
            if view_score_prior_mask is not None:
                view_score_prior_mask = torch.as_tensor(
                    view_score_prior_mask,
                    device=img.device,
                    dtype=torch.bool)
            depth_images = batch_inputs_dict.get('depth_imgs')
            if depth_images is None:
                raise KeyError(
                    'depth_imgs is required for pixel-level occlusion '
                    'checking in 2D-3D point fusion.')
            points_imgfeat, img_feat_valid_flag, img_feat_valid_flag_each = batch_point_sample_in_visible(# (N, C), (N,)
                img_meta,
                img_features=img_features[-1][idx],# 输入:2D特征图Ui
                points=feat_dict['fp_xyz'][-1][idx],# 输入:3D点坐标points
                views_points=batch_data_samples[idx].metainfo.get(
                    'views_points'),
                voxel_size = self.voxel_size,
                proj_mat=proj_mat,# 输入: 用于“Back-project”的矩阵
                depth_proj_mat=depth_proj_mat,
                coord_type=self.coord_type,
                img_scale_factor=img_scale_factor,
                img_crop_offset=img_crop_offset,
                img_flip=img_flip,
                img_pad_shape=img.shape[-2:],
                img_shape=img_meta['img_shape'][:2],
                aligned=True,
                return_valid_flag=True,
                text_global_features_for_att=text_global_features_for_att[idx],# 输入:文本引导信号Gt
                img_features_for_att=img_features_for_att[idx],
                img_point_features_for_att=img_point_features_for_att[idx],
                depth_images=depth_images[idx],
                view_score_prior=view_score_prior,
                view_score_prior_mask=view_score_prior_mask,
                view_score_prior_weight=
                    self.bridge_view_score_prior_weight)
            points_imgfeats.append(
                points_imgfeat)  # all sample
            img_feat_valid_flags.append(img_feat_valid_flag)# last_level
        # ======================================================================
        # 阶段三：ADVP - 自适应双视觉感知 (对应图3c)
        # ======================================================================

        # --- 步骤5：执行核心的融合逻辑 (调用外部函数) ---
        points_imgfeats = torch.stack(points_imgfeats)#B,N,C# 这就是 Zi
        img_feat_valid_flags = torch.stack(img_feat_valid_flags)#B,N
        # ----------------------------------------------------------------------
        # 关键的外部函数调用：self.fusion_map (即 VisionFusion 类)
        # 这个函数是ADVP流程的“黑匣子”实现。
        # ----------------------------------------------------------------------
        feat_dict['fp_features'][-1] = self.fusion_map(
            feat_dict['fp_features'][-1].transpose(1,2),# 输入1: Zp (原始3D特征)
            points_imgfeats,
            camera_valid_mask=img_feat_valid_flags
            ).transpose(1,2)#B,C,N
        feat_dict['img_feat_valid_flags'] = img_feat_valid_flags
        # VisionFusion类的内部逻辑:
        # 1. Concatenate: 将 Zp 和 Zi 拼接在一起。
        # 2. MLP + Sigmoid: 通过一个小型网络学习逐通道的注意力权重。
        # 3. Element-wise Multiplication: 将权重与拼接后的特征相乘。
        # 4. FC Layer: 通过一个全连接层得到最终的融合特征。
        
        # 输出: 更新后的 feat_dict['fp_features'][-1]，这就是图3c中最终输出的 Zv
        # 这个Zv是最终的、密集的、融合了双视觉信息的特征，将被送入MCGR模块。
        return feat_dict, aux_losses
    
    def extract_text_feat(
        self, batch_inputs_dict: Dict[str,
                                      Tensor], batch_data_samples: SampleList,):
        text_prompts = [
            data_samples.question for data_samples in batch_data_samples
        ]  # txt list
        tokenized = self.tokenizer.batch_encode_plus(
            text_prompts, padding='longest',max_length=self.text_max_length, truncation=True,
            return_tensors='pt').to(batch_inputs_dict['points'][0].device)
        encoded_text = self.text_encoder(**tokenized)
        text_feats = self.text_feat_map(encoded_text.last_hidden_state)
        text_token_mask = tokenized.attention_mask.bool()
        text_dict = dict(text_feats=text_feats,
                         text_token_mask=text_token_mask,
                         text_global_token=(text_feats*text_token_mask.unsqueeze(2)).sum(1)/text_token_mask.sum(1,keepdim=True)
                         )# (bs, max_text_length)
        return text_dict

    def _semantic_fps_indices(self,
                              point_feats: Tensor,
                              point_pos: Tensor,
                              text_global_token: Tensor,
                              image_valid_mask: Optional[Tensor] = None
                              ) -> Tensor:
        """Select geometrically diverse points that are relevant to a question."""
        batch_size, num_points, channels = point_feats.shape
        num_queries = min(self.vision_num_queries, num_points)
        candidate_count = min(
            num_points,
            max(num_queries,
                num_queries * self.semantic_sampling_pool_factor))
        candidate_indices = furthest_point_sample(
            point_pos.contiguous(), candidate_count)
        candidate_indices_long = candidate_indices.long()

        semantic_count = min(
            num_queries,
            int(round(num_queries * self.semantic_sampling_ratio)))
        if semantic_count == 0:
            return candidate_indices[:, :num_queries]
        if text_global_token.shape != (batch_size, channels):
            raise ValueError(
                'Question and point features must share the same shape for '
                'semantic sampling, got '
                f'{tuple(text_global_token.shape)} and '
                f'{(batch_size, channels)}.')

        candidate_feats = gather_points(
            point_feats.transpose(1, 2).contiguous(),
            candidate_indices).transpose(1, 2)
        relevance = (
            F.normalize(candidate_feats, dim=-1) *
            F.normalize(text_global_token, dim=-1).unsqueeze(1)
        ).sum(dim=-1)

        if image_valid_mask is not None:
            candidate_image_valid = torch.gather(
                image_valid_mask, 1, candidate_indices_long)
            relevance = relevance + 0.05 * candidate_image_valid.to(
                relevance.dtype)

        semantic_positions = relevance.topk(
            semantic_count, dim=1).indices
        semantic_indices = torch.gather(
            candidate_indices_long, 1, semantic_positions)

        selected_indices = []
        for batch_index in range(batch_size):
            is_semantic = torch.zeros(
                candidate_count,
                dtype=torch.bool,
                device=candidate_indices.device)
            is_semantic.scatter_(
                0, semantic_positions[batch_index], True)
            geometric_indices = candidate_indices_long[
                batch_index][~is_semantic]
            geometric_indices = geometric_indices[
                :num_queries - semantic_count]
            selected_indices.append(torch.cat([
                semantic_indices[batch_index], geometric_indices
            ]))
        return torch.stack(
            selected_indices, dim=0).to(dtype=candidate_indices.dtype)


    #(多模态融合 - MCGR)
    def forward_transformer(self,
                            point_feats: Tensor,      # (B=12, Q=256, C=1024) # Q: 采样的查询点数（PointNet2最后一层采样数）
                            point_pos: Tensor,        # (B=12, Q=256, 3)
                            point_mask: Tensor,       # (B=12, Q=256) 或 None
                            text_dict: Dict,
                            full_point_feats: Tensor = None,  # (B=12, N=40000, C=1024)
                            full_point_pos: Tensor = None,     # (B=12, N=40000, 3)
                            full_point_mask: Tensor = None     # (B=12, N=40000) 或 None
                            ) -> Dict:
        #feats: mapping and add pos embedding
        # --- 步骤1：为稀疏/密集特征添加位置编码 ---
        point_feats = self.visual_feat_map(point_feats)
        point_feats += self.pos_embedding(point_pos)
        point_feats = self.fusion_encoder_visual_pre_norm(point_feats)
        
        full_point_feats = self.full_visual_feat_map(full_point_feats)
        full_point_feats += self.full_pos_embedding(full_point_pos)
        full_point_feats = self.fusion_encoder_full_visual_pre_norm(full_point_feats)
        # --- 步骤2：打包输入并送入融合编码器 ---
        fusion_encoder_inputs_dict = dict(
            lang_feats = text_dict['text_feats'],
            lang_attention_mask = text_dict['text_token_mask'],
            visual_feats = point_feats,# 稀疏视觉特征 (作为Query)
            visual_attention_mask = point_mask,
            full_visual_feats = full_point_feats,# 密集视觉特征 (作为Key/Value)
            full_visual_attention_mask = full_point_mask,
            )
        # 关键调用：执行MCGR的核心逻辑
        fusion_output = self.fusion_encoder(**fusion_encoder_inputs_dict)
        # --- 步骤3：准备并返回给各个任务头的数据 ---
        head_inputs_dict = dict(fusion_feat_visual=fusion_output['visual_feats'],
                                visual_mask=fusion_encoder_inputs_dict['visual_attention_mask'], 
                                fusion_feat_language=fusion_output['lang_feats'], 
                                language_mask=fusion_encoder_inputs_dict['lang_attention_mask'],
                                fusion_feat_pooler=fusion_output.get('pooler_feat',None),
                                bridge_scene_tokens=point_feats,
                                )
        
        
        return head_inputs_dict
    def loss(self, batch_inputs_dict: dict, batch_data_samples: SampleList,
             **kwargs) -> Union[dict, list]:        
        """Calculate losses from a batch of inputs dict and data samples.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                'points', 'img' keys.

                    - points (list[torch.Tensor]): Point cloud of each sample.
                    - imgs (torch.Tensor, optional): Image of each sample.

            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`, `gt_panoptic_seg_3d` and `gt_sem_seg_3d`.

        Returns:
            dict: A dictionary of loss components.
        """
        # 1. 提取所有需要的特征
        text_dict = self.extract_text_feat(batch_inputs_dict, batch_data_samples)
        feat_dict, view_gnn_aux_losses = self.extract_feat(
            batch_inputs_dict, 
            batch_data_samples,
            text_dict=text_dict
        )
        points = batch_inputs_dict['points']
        batch_size = len(points)
        losses = {}
        # 2. 从密集的视觉特征中采样出稀疏候选特征 (FPS)
        full_point_feats = feat_dict['fp_features'][-1].transpose(1,2).contiguous() #B,seed_num,hidden_size
        full_point_pos = feat_dict['fp_xyz'][-1]
        point_mask = None #B,proposal_num

        fps_idx = self._semantic_fps_indices(
            self.visual_feat_map(full_point_feats),
            full_point_pos,
            text_dict['text_global_token'],
            feat_dict.get('img_feat_valid_flags'))
        point_feats = gather_points(full_point_feats.transpose(1,2).contiguous(), fps_idx).transpose(1,2) #B,proposal_num,hidden_size
        point_pos = gather_points(full_point_pos.transpose(1,2).contiguous(), fps_idx).transpose(1,2) #B,proposal_num,3
        # 3. 将所有特征送入Transformer进行融合
        head_inputs_dict = self.forward_transformer(point_feats=point_feats,
                                                    point_pos=point_pos,
                                                    point_mask=point_mask,
                                                    text_dict=text_dict,
                                                    full_point_feats=full_point_feats,
                                                    full_point_pos=full_point_pos)
                                                    
        # 4. 将融合后的特征送入不同的任务头计算损失
        losses = {} # 初始化 losses
        
        #将 ViewGNNEncoder 的辅助损失加入总 losses
        if view_gnn_aux_losses:
            losses.update(view_gnn_aux_losses)

        qa_losses = self.qa_head.loss(**head_inputs_dict,
                                     ret_fusion_feat=True,
                                     batch_data_samples=batch_data_samples)
        losses.update(qa_losses)

        if self.with_bridgeqa_branch:
            losses.update(self.bridgeqa_branch.loss(
                images=batch_inputs_dict['bridge_imgs'],
                scene_tokens=head_inputs_dict['bridge_scene_tokens'],
                scene_mask=point_mask,
                batch_data_samples=batch_data_samples))
        
        if self.with_target_bbox_head:
            ref_loc_losses = self.target_bbox_head.loss(**head_inputs_dict,
                                                    points=points, 
                                                    aggregated_points=point_pos, 
                                                    batch_data_samples=batch_data_samples)
            losses.update(ref_loc_losses)
        if self.with_target_cls_head:
            fusion_feat = qa_losses['fusion_feat']
            ref_cls_loss = self.target_cls_head.loss(fusion_feat,batch_data_samples=batch_data_samples)
            losses.update(ref_cls_loss)
        if self.with_situation_predict_head:
            fusion_feat = qa_losses['fusion_feat']
            situation_predict_loss = self.situation_predict_head.loss(fusion_feat,batch_data_samples=batch_data_samples)
            losses.update(situation_predict_loss)  
        if self.fusion_encoder.config.use_moe: # 检查是否启用了MoE
            total_loss_aux = self.fusion_encoder.get_aux_loss()
            losses['loss_moe_aux'] = total_loss_aux
        losses = self.loss_collect(losses)
        return losses
    def loss_collect(self, losses_dict):
        """
        Collects key-value pairs from the input dictionary where the key contains the word 'loss'.

        Args:
            losses_dict (dict): A dictionary containing various key-value pairs.

        Returns:
            dict: A dictionary containing only the key-value pairs where the key contains 'loss'.
        """
        # Create a new dictionary to store the key-value pairs with 'loss' in the key
        filtered_losses = {key: value for key, value in losses_dict.items() if 'loss' in key.lower()}

        return filtered_losses
    def add_prefix_to_loss_dict_keys(self, d, prefix):
        """
        给字典中的所有键添加指定前缀。

        Args:
            d (dict): 需要处理的字典。
            prefix (str): 要添加的前缀字符串。

        Returns:
            dict: 添加前缀后的新字典。
        """
        new_dict = {}
        for key, value in d.items():
            new_key = f"{prefix}{key}"
            if isinstance(value, dict):
                new_dict[new_key] = self.add_prefix_to_loss_dict_keys(value, prefix)
            else:
                if 'loss' in key:
                    new_dict[new_key] = value
                else:
                    new_dict[key] = value
        return new_dict
    
    def predict(self, batch_inputs_dict, batch_data_samples,**kwargs):
        text_dict = self.extract_text_feat(batch_inputs_dict, batch_data_samples)
        feat_dict, _ = self.extract_feat(batch_inputs_dict, batch_data_samples,text_dict=text_dict)
        full_point_feats = feat_dict['fp_features'][-1].transpose(1,2).contiguous() #B,seed_num,hidden_size
        full_point_pos = feat_dict['fp_xyz'][-1]
        batch_size = full_point_feats.shape[0]
        point_mask = None #B,proposal_num
        fps_idx = self._semantic_fps_indices(
            self.visual_feat_map(full_point_feats),
            full_point_pos,
            text_dict['text_global_token'],
            feat_dict.get('img_feat_valid_flags'))
        point_feats = gather_points(full_point_feats.transpose(1,2).contiguous(), fps_idx).transpose(1,2) #B,proposal_num,hidden_size
        point_pos = gather_points(full_point_pos.transpose(1,2).contiguous(), fps_idx).transpose(1,2) #B,proposal_num,3
        head_inputs_dict = self.forward_transformer(point_feats=point_feats,
                                                  point_pos=point_pos,
                                                  point_mask=None,
                                                  text_dict=text_dict,
                                                  full_point_feats=full_point_feats,
                                                  full_point_pos=full_point_pos)
        hire_logits, _ = self.qa_head.forward(
            **head_inputs_dict, batch_data_samples=batch_data_samples)
        results_list = F.softmax(hire_logits, dim=1)

        bridge_results = None
        if self.with_bridgeqa_branch:
            bridge_results = self.bridgeqa_branch.predict(
                images=batch_inputs_dict['bridge_imgs'],
                scene_tokens=head_inputs_dict['bridge_scene_tokens'],
                scene_mask=point_mask,
                batch_data_samples=batch_data_samples)
            results_list, bridge_fusion_weights = \
                self.bridgeqa_branch.fuse_scores(
                    results_list, bridge_results['scores'])

        for index, (data_sample, pred_scores) in enumerate(zip(
                batch_data_samples, results_list)):
            data_sample.pred_scores = pred_scores
            if bridge_results is not None:
                data_sample.pred_scores_hire = F.softmax(
                    hire_logits[index], dim=0)
                data_sample.pred_scores_bridge = \
                    bridge_results['scores'][index]
                data_sample.bridge_fusion_weight = \
                    bridge_fusion_weights[index].squeeze(0)
        return batch_data_samples
    
    def forward(self,
                inputs: Union[dict, List[dict]],
                data_samples: Optional[List] = None,
                mode: str = 'tensor',
                **kwargs) -> ForwardResults:
        """The unified entry for a forward process in both training and test.

        The method should accept three modes: "tensor", "predict" and "loss":

        - "tensor": Forward the whole network and return tensor or tuple of
        tensor without any post-processing, same as a common nn.Module.
        - "predict": Forward and return the predictions, which are fully
        processed to a list of :obj:`Det3DDataSample`.
        - "loss": Forward and return a dict of losses according to the given
        inputs and data samples.

        Note that this method doesn't handle neither back propagation nor
        optimizer updating, which are done in the :meth:`train_step`.

        Args:
            inputs  (dict | list[dict]): When it is a list[dict], the
                outer list indicate the test time augmentation. Each
                dict contains batch inputs
                which include 'points' and 'imgs' keys.

                - points (list[torch.Tensor]): Point cloud of each sample.
                - imgs (torch.Tensor): Image tensor has shape (B, C, H, W).
            data_samples (list[:obj:`Det3DDataSample`],
                list[list[:obj:`Det3DDataSample`]], optional): The
                annotation data of every samples. When it is a list[list], the
                outer list indicate the test time augmentation, and the
                inter list indicate the batch. Otherwise, the list simply
                indicate the batch. Defaults to None.
            mode (str): Return what kind of value. Defaults to 'tensor'.

        Returns:
            The return type depends on ``mode``.

            - If ``mode="tensor"``, return a tensor or a tuple of tensor.
            - If ``mode="predict"``, return a list of :obj:`Det3DDataSample`.
            - If ``mode="loss"``, return a dict of tensor.
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples, **kwargs)
        elif mode == 'predict':
            return self.predict(inputs, data_samples, **kwargs)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')
    def add_pred_to_datasample(
        self,
        data_samples: SampleList,
        data_instances_3d: Optional[InstanceList] = None,
        data_instances_2d: Optional[InstanceList] = None,
    ) -> SampleList:
        """Convert results list to `Det3DDataSample`.

        Subclasses could override it to be compatible for some multi-modality
        3D detectors.

        Args:
            data_samples (list[:obj:`Det3DDataSample`]): The input data.
            data_instances_3d (list[:obj:`InstanceData`], optional): 3D
                Detection results of each sample.
            data_instances_2d (list[:obj:`InstanceData`], optional): 2D
                Detection results of each sample.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input. Each Det3DDataSample usually contains
            'pred_instances_3d'. And the ``pred_instances_3d`` normally
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels_3d (Tensor): Labels of 3D bboxes, has a shape
              (num_instances, ).
            - bboxes_3d (Tensor): Contains a tensor with shape
              (num_instances, C) where C >=7.

            When there are image prediction in some models, it should
            contains  `pred_instances`, And the ``pred_instances`` normally
            contains following keys.

            - scores (Tensor): Classification scores of image, has a shape
              (num_instance, )
            - labels (Tensor): Predict Labels of 2D bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Contains a tensor with shape
              (num_instances, 4).
        """

        assert (data_instances_2d is not None) or \
               (data_instances_3d is not None),\
               'please pass at least one type of data_samples'

        if data_instances_2d is None:
            data_instances_2d = [
                InstanceData() for _ in range(len(data_instances_3d))
            ]
        if data_instances_3d is None:
            data_instances_3d = [
                InstanceData() for _ in range(len(data_instances_2d))
            ]

        for i, data_sample in enumerate(data_samples):
            data_sample.pred_instances_3d = data_instances_3d[i]
            data_sample.pred_instances = data_instances_2d[i]
        return data_samples
