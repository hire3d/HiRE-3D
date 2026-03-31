import torch
import torch.nn as nn
from mmengine.model import BaseModule
from embodiedqa.registry import MODELS
from torch_geometric.nn import GATConv, GCNConv
import torch.nn.functional as F
try:
    from torch_geometric.nn import GCNConv
except ImportError:
    GCNConv = None
    raise ImportError(
        'Please install torch_geometric following the official instructions: '
        'https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html'
    )

@MODELS.register_module()
class ViewGNNEncoder(BaseModule):
    """
    使用GNN和Self-Attention来编码多视角之间的空间和语义关系。
    """
    def __init__(self, in_channels, hidden_channels, num_gnn_layers=1, 
                 k_neighbors=4, 
                 num_gat_heads=4,
                 num_sa_heads=8, 
                 dropout=0.3,
                 ffn_channels=1024,
                 loss_weight_gnn=0.1,
                 loss_weight_sa=0.1,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.k = k_neighbors
        self.loss_weight_gnn = loss_weight_gnn
        self.loss_weight_sa = loss_weight_sa

        # --- GNN 部分 ---
        self.gnn_input_proj = nn.Linear(in_channels, hidden_channels)
        self.gnn_convs = nn.ModuleList()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        # ⬇️⬇️⬇️ 关键修改：将GCNConv替换为GATConv ⬇️⬇️⬇️
        # GAT的第一层
        # 注意：多头注意力的输出维度会自动乘以头数，所以我们需要调整输出通道数
        self.gnn_convs.append(GATConv(hidden_channels, hidden_channels // num_gat_heads, heads=num_gat_heads))

        # GAT的后续层，输入维度需要是 hidden_channels (因为多头特征会自动拼接)
        for _ in range(num_gnn_layers - 1):
            self.gnn_convs.append(GATConv(hidden_channels, hidden_channels // num_gat_heads, heads=num_gat_heads))

        # --- Self-Attention 部分 (全新) ---
        # 这是一个标准的Transformer编码器层结构
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_channels, 
            num_heads=num_sa_heads, 
            dropout=dropout,  # 添加dropout
            batch_first=True  # 这是一个关键参数，让输入形状可以是(Batch, Seq, Dim)
        )
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, ffn_channels),
            nn.GELU(),
            nn.Dropout(dropout),  # 添加dropout
            nn.Linear(ffn_channels, hidden_channels),
            nn.Dropout(dropout)   # 添加dropout
        )
        self.norm2 = nn.LayerNorm(hidden_channels)

        # --- 输出层 ---
        self.output_proj = nn.Linear(hidden_channels, in_channels)

    def _compute_gnn_loss(self, gnn_feats, coords, dist_thresh=0.5):
        """
        计算几何一致性损失：物理距离近的节点，特征应该相似。
        Args:
            gnn_feats: (N_views, C) 当前样本的GNN输出特征
            coords: (N_views, 3) 当前样本的相机中心坐标
        """
        if coords.shape[0] < 2: return torch.tensor(0.0).to(gnn_feats.device)

        # 1. 计算物理距离矩阵
        phys_dist = torch.cdist(coords, coords) # (N, N)
        
        # 2. 计算特征余弦相似度 (值域 -1 到 1)
        # 先归一化
        feats_norm = F.normalize(gnn_feats, p=2, dim=1)
        feat_sim = torch.mm(feats_norm, feats_norm.t()) # (N, N)

        # 3. 定义正负样本掩码
        # 正样本：物理距离小于阈值 (例如 0.5米)
        # 负样本：物理距离大于 2倍阈值 (拉开差距)
        pos_mask = (phys_dist < dist_thresh) & (phys_dist > 0) # 去掉自己对自己
        neg_mask = phys_dist > (dist_thresh * 2.0)

        loss = torch.tensor(0.0).to(gnn_feats.device)
        count = 0
        
        # 4. 计算对比损失
        if pos_mask.any():
            # 正样本：希望相似度接近 1，即 (1 - sim) 越小越好
            loss += (1.0 - feat_sim[pos_mask]).mean()
            count += 1
        
        if neg_mask.any():
            # 负样本：希望相似度接近 0 (或者小于某个margin)，使用 ReLU 防止过度惩罚
            # max(0, sim - 0.2) -> 希望相似度小于 0.2
            loss += F.relu(feat_sim[neg_mask] - 0.2).mean()
            count += 1
            
        return loss / (count + 1e-6)
    def _compute_sa_loss(self, visual_feats, text_feats, temperature=0.07):
        """
        计算视文对齐损失 (InfoNCE Loss)
        Args:
            visual_feats: (B, V, C) 经过SA后的视觉特征
            text_feats: (B, C) 问题的文本特征 (由SBERT或LSTM提取)
        """
        # 1. 视觉特征聚合 (Max Pooling)，得到每个样本的全局视觉表示
        # (B, V, C) -> (B, C)
        global_visual = visual_feats.max(dim=1)[0] 

        # 2. 归一化
        visual_norm = F.normalize(global_visual, p=2, dim=1)
        text_norm = F.normalize(text_feats, p=2, dim=1)

        # 3. 计算相似度矩阵 (B, B)
        # 对角线是正样本 (Image_i 匹配 Text_i)
        logits = torch.matmul(visual_norm, text_norm.t()) / temperature

        # 4. 生成标签 (0, 1, 2, ... B-1)
        batch_size = visual_feats.shape[0]
        labels = torch.arange(batch_size).to(visual_feats.device)

        # 5. 交叉熵损失 (让对角线上的值最大)
        loss = F.cross_entropy(logits, labels)
        return loss
    def forward(self, view_features, batch_data_samples, text_features):
        """
        Args:
            view_features (Tensor): 形状为 (B, V, C) 的多视角全局特征 (Gi)
            batch_data_samples (list): 包含metainfo的数据样本列表

        Returns:
            Tensor: 形状为 (B, V, C) 的、经过GNN+SA增强的视角特征
        """
        batch_size, num_views, _ = view_features.shape
        device = view_features.device
        # 初始化辅助损失
        total_gnn_loss = torch.tensor(0.0).to(device)

        # == 第一阶段: GNN处理，捕捉“局部空间关系”

        # 首先将输入特征投影到GNN的工作维度
        x_gnn = self.gnn_input_proj(view_features)

        # 逐个样本处理，因为每个样本的图结构（相机位置）都不同
        gnn_features_list = []
        for i in range(batch_size):
            # 从metainfo中获取每个视角看到的点云
            views_points = batch_data_samples[i].metainfo.get('views_points')

            # 如果当前样本没有'views_points'信息，则无法构建图，直接跳过GNN处理
            if views_points is None or len(views_points) == 0:
                print(f"--- GNN 警告: 样本 {i} 未找到 'views_points' 信息，跳过GNN处理！ ---")
                gnn_features_list.append(x_gnn[i]) # 使用投影后的原始特征
                continue

            # 计算每个视角看到点云的中心点，作为相机位置的近似
            try:
                view_centers = [vp[:, :3].mean(dim=0) for vp in views_points]
                view_centers = torch.stack(view_centers).to(view_features.device) # 形状 (V, 3)
            except (RuntimeError, IndexError) as e:
                print(f"--- GNN 警告: 样本 {i} 的 'views_points' 数据格式异常，跳过GNN处理！ 错误: {e} ---")
                gnn_features_list.append(x_gnn[i])
                continue

            # 使用KNN（K近邻）算法构建图的边
            dist_matrix = torch.cdist(view_centers, view_centers)
            _, neighbors = torch.topk(dist_matrix, k=self.k + 1, largest=False, dim=1)

            edge_index_sources = torch.arange(
                num_views, device=view_features.device).view(-1,1).repeat(1, self.k)
            edge_index_targets = neighbors[:, 1:] # 忽略到自身的连接

            edge_index = torch.stack([
                edge_index_sources.flatten(),
                edge_index_targets.flatten()
            ], dim=0)

            # --- GNN前向传播 ---(添加了残差连接)将每一层的输入直接加到该层的输出上面去
            # 对当前样本的特征进行图卷积计算
            temp_features = x_gnn[i]
            for conv in self.gnn_convs:
                identity = temp_features
                out = conv(temp_features, edge_index)
                temp_features = identity + out # 残差
            temp_features = F.relu(temp_features)
            gnn_features_list.append(temp_features)
            if self.training: # 只在训练时计算
                total_gnn_loss += self._compute_gnn_loss(temp_features, view_centers)

        # 将处理完的批次数据重新堆叠起来
        gnn_output = torch.stack(gnn_features_list) # 形状: (B, V, C_hidden)
        if batch_size > 0:
            total_gnn_loss = total_gnn_loss / batch_size


        # == 第二阶段: Self-Attention处理，捕捉“全局语义关系”

        # --- 步骤 2.1: Pre-Norm Self-Attention ---
        # 先记录残差连接的输入
        identity_sa = gnn_output
        # 先进行Layer Normalization
        x_norm = self.norm1(gnn_output)
        # 将归一化后的特征送入自注意力层
        sa_output, _ = self.self_attention(x_norm, x_norm, x_norm)
        # 最后再进行残差连接
        x_sa = identity_sa + sa_output

        # --- 步骤 2.2: Pre-Norm FFN ---
        # 同样，先记录残差连接的输入
        identity_ffn = x_sa
        # 先进行Layer Normalization
        x_norm = self.norm2(x_sa)
        # 将归一化后的特征送入FFN
        ffn_output = self.ffn(x_norm)
        # 最后再进行残差连接
        x_ffn = identity_ffn + ffn_output
        total_sa_loss = torch.tensor(0.0).to(device)
        if self.training:
            # 从batch_data_samples中提取文本特征
            text_features = torch.stack([
                sample.metainfo.get('text_feature', torch.zeros(gnn_output.size(-1)).to(device))
                for sample in batch_data_samples
            ]).to(device)  # 形状: (B, C)
            total_sa_loss = self._compute_sa_loss(x_ffn, text_features)



        # == 第三阶段: 输出
        
        # 将最终得到的特征通过一个线性层，映射回原始的输入维度
        final_output = self.output_proj(x_ffn)
        out_features = view_features + final_output
        if self.training and text_features is not None:
            aux_losses = {
                'loss_gnn': total_gnn_loss * self.loss_weight_gnn,
                'loss_sa': total_sa_loss * self.loss_weight_sa
            }
            return out_features, aux_losses
        # 将最终输出与最原始的输入相加
        return view_features + final_output
        #return view_features
        
