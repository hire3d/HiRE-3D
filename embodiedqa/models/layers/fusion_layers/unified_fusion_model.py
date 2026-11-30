import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from mmengine.model import BaseModule
from mmengine import ConfigDict  # 新增：导入 ConfigDict
from embodiedqa.registry import MODELS
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention, BaseTransformerLayer
from typing import Dict, List, Optional, Tuple, Union
import einops
from mmengine.logging import print_log # 导入日志

# 用于替换原有的FFN，实现专家混合以提高模型容量和效率
@MODELS.register_module()
class MoEFFN(BaseModule):
    def __init__(self, 
                 embed_dims, 
                 feedforward_channels, 
                 num_fcs=2, 
                 ffn_drop=0.1, 
                 dropout_layer=None,
                 act_cfg=dict(type='ReLU', inplace=True), 
                 add_identity=True,
                 num_experts=4, 
                 top_k=2,
                 aux_loss_weight=0.001,
                 gate_temp=1.0,                   # 新增：温度参数，<1 更专家化
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.add_identity = add_identity
        self.embed_dims = embed_dims
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight
        self.gate_temp = gate_temp
        if not 1 <= top_k <= num_experts:
            raise ValueError(
                'MoE top_k must be between 1 and num_experts.')
        if gate_temp <= 0:
            raise ValueError('MoE gate_temp must be greater than zero.')
        self._token_mask = None

        # 门控网络
        self.gate = nn.Linear(embed_dims, num_experts, bias=False)
        # 初始化扰动，打破对称性
        nn.init.normal_(self.gate.weight, mean=0.0, std=1e-2)
        
        # 专家委员会
        self.experts = nn.ModuleList([
            FFN(
                embed_dims=embed_dims,
                feedforward_channels=feedforward_channels,
                num_fcs=num_fcs,
                ffn_drop=ffn_drop,
                act_cfg=act_cfg,
                add_identity=False,
                dropout_layer=dropout_layer
            ) for _ in range(num_experts)
        ])
        
        self.register_buffer('loss_aux_buffer', torch.tensor(0.0))
        self.loss_aux = None
        self.tokens_per_expert_prob_for_log = None

    def set_token_mask(self, token_mask: Optional[torch.Tensor]):
        self._token_mask = token_mask


    def forward(self, x: torch.Tensor, identity: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, channel = x.shape
        x_flat = x.reshape(-1, channel)
        token_mask = self._token_mask
        self._token_mask = None
        if token_mask is None:
            token_mask = torch.ones(
                x_flat.shape[0], dtype=torch.bool, device=x.device)
        else:
            if token_mask.shape != x.shape[:2]:
                raise ValueError(
                    'MoE token mask must have shape (B,L), got '
                    f'{tuple(token_mask.shape)} for input {tuple(x.shape)}.')
            token_mask = token_mask.to(
                device=x.device, dtype=torch.bool).reshape(-1)

        routed_x = x_flat[token_mask]
        num_tokens = routed_x.shape[0]
        if num_tokens == 0:
            self.loss_aux = x.sum() * 0.0
            self.tokens_per_expert_prob_for_log = x.new_zeros(
                self.num_experts)
            if self.add_identity:
                return x if identity is None else identity
            return torch.zeros_like(x)

        # 使用温度控制 softmax 尖锐度

        gate_logits = self.gate(routed_x) / self.gate_temp
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)#稀疏筛选，只选择top_k个专家
        top_k_weights = F.softmax(top_k_logits, dim=-1, dtype=torch.float32).type_as(routed_x)#加权 归一

        #计算辅助负载均衡损失
        gate_probs = F.softmax(gate_logits, dim=-1, dtype=torch.float32)
        importance = torch.mean(gate_probs, dim=0)
        
        flat_top_k_indices = top_k_indices.flatten().long().to(x.device)
        expert_counts = F.one_hot(flat_top_k_indices, num_classes=self.num_experts).float().to(x.device)
        tokens_per_expert_count = torch.sum(expert_counts, dim=0)
        
        load = tokens_per_expert_count / float(num_tokens * max(1, self.top_k))
        load_balance_loss = float(self.num_experts) * torch.sum(importance * load)

        loss_aux = load_balance_loss * self.aux_loss_weight

        # 保存带梯度的 loss 供 get_aux_loss 使用
        self.loss_aux = loss_aux
        
        # 安全地存入 buffer (无梯度)，给日志打印用，防止设备报错
        try:
            self.loss_aux_buffer.data = loss_aux.detach().to(self.loss_aux_buffer.device)
        except Exception:
            self.loss_aux_buffer.data = torch.tensor(float(loss_aux.item()), device=self.loss_aux_buffer.device)

        self.tokens_per_expert_prob_for_log = importance.detach()

        flat_token_indices = torch.arange(num_tokens).to(x.device).repeat_interleave(self.top_k)
        combined_expert_indices = flat_top_k_indices
        combined_token_indices = flat_token_indices


        # expanded_x = x_flat[combined_token_indices]
        # weighted_x = expanded_x * top_k_weights.flatten().unsqueeze(1)
        # processed_x_flat = torch.zeros_like(weighted_x)
        # # [循环调度]：遍历每一个专家处理分配给它的那一部分数据       
        # for i in range(self.num_experts):
        #     expert_mask = (combined_expert_indices == i)
        #     if expert_mask.any():
        #         processed_x_flat[expert_mask] = self.experts[i](weighted_x[expert_mask])

        expanded_x = routed_x[combined_token_indices]
        # 1. 提取对应的权重
        current_weights = top_k_weights.flatten().unsqueeze(1)

        processed_x_flat = torch.zeros_like(expanded_x)

        for i in range(self.num_experts):
            expert_mask = (combined_expert_indices == i)
            if expert_mask.any():
                # 2. 专家处理原始输入 (expanded_x)
                expert_out = self.experts[i](expanded_x[expert_mask])
                # 3. 结果乘权重
                processed_x_flat[expert_mask] = expert_out * current_weights[expert_mask]

                
        routed_y = processed_x_flat.view(
            num_tokens, self.top_k, -1).sum(dim=1)
        y_flat = torch.zeros_like(x_flat)
        y_flat[token_mask] = routed_y
        y = y_flat.reshape(batch_size, seq_len, channel)
        if self.add_identity:
            if identity is None:
                identity = x
            y = y + identity
            
        return y

# Multimodal Context-guided Reasoning (MCGR) module
@MODELS.register_module()
class CrossModalityEncoder(BaseModule):
    def __init__(self, hidden_size=768, num_attention_heads=12, num_hidden_layers=3, hidden_dropout_prob=0.1, use_full_visual_feat=True, 
                 use_moe=False, num_experts=4, moe_top_k=2,
                 aux_loss_weight=0.001, gate_temp=1.0,
                 moe_log_interval=100):
        super().__init__()
        if moe_log_interval < 0:
            raise ValueError('moe_log_interval cannot be negative.')
        self.config = ConfigDict(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            hidden_dropout_prob=hidden_dropout_prob,
            use_full_visual_feat=use_full_visual_feat,
            use_moe=use_moe,
            num_experts=num_experts,
            moe_top_k=moe_top_k,
            aux_loss_weight=aux_loss_weight,
            gate_temp=gate_temp,
            moe_log_interval=moe_log_interval,

        )
        self.register_buffer(
            '_moe_log_step', torch.zeros((), dtype=torch.long),
            persistent=False)

        self.fusion_blocks = nn.ModuleList([
            FusionBlock(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                hidden_dropout_prob=hidden_dropout_prob,
                use_full_visual_feat=use_full_visual_feat,
                use_moe=use_moe,
                num_experts=num_experts,
                moe_top_k=moe_top_k,
                aux_loss_weight=aux_loss_weight,
                gate_temp=gate_temp
            )
            for _ in range(num_hidden_layers)
        ])

    def forward(
        self,
        lang_feats,
        lang_attention_mask,
        visual_feats,
        visual_attention_mask,
        full_visual_feats,
        full_visual_attention_mask=None,
        **kwargs,
    ):
        """
        Args:
            lang_feats (torch.Tensor): The language feature tensor of shape (B, seq_len, hidden_size).
            lang_attention_mask (torch.Tensor): The language attention mask of shape (B, seq_len).
            visual_feats (torch.Tensor): The vision feature tensor of shape (B, seq_len, hidden_size).
            visual_attention_mask (torch.Tensor): The vision attention mask of shape (B, seq_len), 1 for tokens that are not masked.
            full_visual_feats (torch.Tensor): The full visual feature tensor of shape (B, seq_len, hidden_size).
            full_visual_attention_mask (torch.Tensor, optional): The full visual attention mask of shape (B, seq_len), 1 for tokens that are not masked.
            **kwargs: Additional keyword arguments.

        Returns:
            dict: A dictionary containing the output of the language feature, the output of the vision feature
        """
        if visual_attention_mask is None:
            visual_attention_mask = torch.ones(visual_feats.shape[:2], device=visual_feats.device)
        if lang_attention_mask is None:
            lang_attention_mask = torch.ones(lang_feats.shape[:2], device=lang_feats.device)
        if full_visual_attention_mask is None:
            full_visual_attention_mask = torch.ones(full_visual_feats.shape[:2], device=full_visual_feats.device)
        
        for fusion_block in self.fusion_blocks:
            lang_feats, visual_feats = fusion_block(
                lang_feats, visual_feats, full_visual_feats,
                lang_attention_mask, visual_attention_mask, full_visual_attention_mask,
            )
        
        output = {
            'lang_feats': lang_feats,
            'visual_feats': visual_feats,
        }


        return output


    def get_aux_loss(self):
        """
        在forward之后被调用，用于收集所有子MoE层暂存的损失
        """
        total_aux_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        
        if self.config.use_moe:
            expert_probs = []
            self._moe_log_step.add_(1)
            should_log = (
                self.config.moe_log_interval > 0 and
                int(self._moe_log_step.item()) %
                self.config.moe_log_interval == 0)
            
            for module in self.modules():
                if isinstance(module, MoEFFN):
                    # 1. 收集带梯度的 Loss
                    if getattr(module, 'loss_aux', None) is not None:
                        total_aux_loss = total_aux_loss + module.loss_aux
                        # 清理反向传播用的字段，避免重复累加
                        module.loss_aux = None
                    # 把 buffer 清零以便下次记录
                    if hasattr(module, 'loss_aux_buffer'):
                        module.loss_aux_buffer.zero_()
                    if (should_log and
                            module.tokens_per_expert_prob_for_log is not None):
                        expert_probs.append(module.tokens_per_expert_prob_for_log)
                    module.tokens_per_expert_prob_for_log = None

            # 计算并记录专家利用率的平均值
            if should_log and expert_probs:
                avg_probs = torch.stack(expert_probs).mean(dim=0)
                avg_probs_percent = avg_probs * 100
                prob_str = ", ".join([f"E{i}: {p:.2f}%" for i, p in enumerate(avg_probs_percent)])
                print_log(f"MoE Expert Avg Utilization: [ {prob_str} ]", logger='current')
                
        return total_aux_loss

    def _init_weights(self):
        """Initialize the weights of the fusion blocks."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)



class FusionBlock(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, hidden_dropout_prob=0.1, use_full_visual_feat=True, 
                 use_moe=False, num_experts=4, moe_top_k=2, aux_loss_weight=0.001,gate_temp=1.0):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.use_full_visual_feat = use_full_visual_feat
        self.use_moe = use_moe

        if self.use_full_visual_feat:
            self.cross_attention = MultiheadAttention(
                embed_dims=hidden_size, 
                num_heads=num_attention_heads, 
                attn_drop=hidden_dropout_prob,
                proj_drop=hidden_dropout_prob,
                batch_first=True
            )
            self.cross_attention_norm = nn.LayerNorm(hidden_size)

        # Transformer层
        if self.use_moe:
            ffn_cfg = dict(
                type='MoEFFN',
                embed_dims=hidden_size,
                feedforward_channels=hidden_size * 4,
                num_fcs=2,
                ffn_drop=hidden_dropout_prob,
                act_cfg=dict(type='GELU'),
                num_experts=num_experts,
                top_k=moe_top_k,
                aux_loss_weight=aux_loss_weight,
                gate_temp=gate_temp,         # 传入温度
            )
        else:
            ffn_cfg = dict(
                type='FFN',
                embed_dims=hidden_size,
                feedforward_channels=hidden_size * 4,
                num_fcs=2,
                ffn_drop=hidden_dropout_prob,
                act_cfg=dict(type='GELU'),
            )
        self.transformer_layer = BaseTransformerLayer(
                    attn_cfgs=dict(
                        type='MultiheadAttention',
                        embed_dims=hidden_size,
                        num_heads=num_attention_heads,
                        attn_drop=hidden_dropout_prob,
                        proj_drop=hidden_dropout_prob,
                        batch_first=True
                    ),
                    ffn_cfgs=ffn_cfg,
                    operation_order=('self_attn', 'norm', 'ffn', 'norm'),
                    norm_cfg=dict(type='LN'),
                    batch_first=True
                )

    def forward(self, lang_feats, 
                visual_feats, 
                full_visual_feats,
                lang_attention_mask=None, 
                visual_attention_mask=None, 
                full_visual_attention_mask=None,
                ): 
        
        if self.use_full_visual_feat:
            new_visual_feats = self.cross_attention(
            query=visual_feats,
            key=full_visual_feats,
            value=full_visual_feats,
            key_padding_mask=full_visual_attention_mask.bool().logical_not(),
        )
            new_visual_feats = self.cross_attention_norm(new_visual_feats)
        else:
            new_visual_feats = visual_feats
        #多模态拼接 把视觉特征和语言特征在特征维度上拼接起来
        concat_feats = torch.cat([new_visual_feats, lang_feats], dim=1)
        concat_mask = torch.cat([visual_attention_mask, lang_attention_mask], dim=-1)
        concat_padding_mask = concat_mask.bool().logical_not()
        if self.use_moe:
            for ffn in self.transformer_layer.ffns:
                if isinstance(ffn, MoEFFN):
                    ffn.set_token_mask(concat_mask)
        
        output = self.transformer_layer(
                    query=concat_feats,
                    key=concat_feats,
                    value=concat_feats,
                    key_padding_mask=concat_padding_mask,
                    query_key_padding_mask=concat_padding_mask,
                )
        
       

        visual_len = new_visual_feats.size(1)
        lang_len = lang_feats.size(1)
        # 将多模态拼接后的输出拆分回视觉特征和语言特征
        new_visual_feats = output[:, :visual_len]
        new_lang_feats = output[:, visual_len:visual_len+lang_len]
        
        return new_lang_feats, new_visual_feats
            
