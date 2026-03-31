# 文件: embodiedqa/models/necks/intra_view_attention.py
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from embodiedqa.registry import MODELS

@MODELS.register_module()
class IntraViewAttention(BaseModule):
    def __init__(self, in_channels, num_heads=8, dropout=0.1, ffn_channels=1024, init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        # 使用一个标准的Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=num_heads,
            dim_feedforward=ffn_channels,
            dropout=dropout,
            activation='gelu',
            batch_first=True, # 接收 (B, L, C) 形状的输入
            norm_first=True   # 采用Pre-Norm结构，更稳定
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 添加一个可学习的 [CLS] token，用于聚合整个视图的信息
        self.cls_token = nn.Parameter(torch.zeros(1, 1, in_channels))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, view_patch_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            view_patch_features (Tensor): Swin Transformer输出的图块特征, 形状 (B*V, L, C)。

        Returns:
            Tensor: 经过视图内注意力聚合后的全局视角特征, 形状 (B*V, C)。
        """
        # B_V 代表 B*V
        B_V, L, C = view_patch_features.shape

        # 将 [CLS] token 扩展到当前批次大小，并拼接到每个序列的开头
        cls_tokens = self.cls_token.expand(B_V, -1, -1)
        x = torch.cat((cls_tokens, view_patch_features), dim=1) # (B*V, L+1, C)

        # 通过Transformer编码器
        output = self.transformer_encoder(x)

        # 提取出第一个token ([CLS] token) 的输出作为整个视图的“智能摘要”
        # 这比简单的平均池化能更好地捕捉关键信息
        smart_summary = output[:, 0] # (B*V, C)

        return smart_summary