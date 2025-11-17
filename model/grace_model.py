"""
GRACE (Graph Contrastive Learning with Adaptive Augmentation)
基于图对比学习的自监督学习模型

核心思想：
1. 对输入图进行两次不同的随机增强，生成两个视图
2. 使用共享的编码器分别编码两个视图
3. 通过对比损失最大化同一节点在两个视图中的表示一致性
4. 同时最小化不同节点之间的表示相似度

相比特征掩码方法的优势：
- 更强的泛化能力：通过多样化的数据增强，模型学习到对扰动不敏感的鲁棒表示
- 更好的结构信息捕获：边扰动增强能让模型学习到更深层的图结构模式
- 无需解码器：直接在表示空间进行对比学习，计算效率更高
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import random
from functools import partial
from .gat import GAT
from .graphsage import GraphSAGE
from utils.utils import create_norm


# ==================== 图数据增强函数 ====================

def drop_edges(g, drop_rate=0.2):
    """
    随机丢弃图中的边
    
    Args:
        g: DGL图对象
        drop_rate: 边丢弃率
    
    Returns:
        增强后的图
    """
    new_g = g.clone()
    num_edges = g.num_edges()
    
    if num_edges == 0:
        return new_g
    
    # 随机选择要保留的边
    num_keep_edges = int(num_edges * (1 - drop_rate))
    perm = torch.randperm(num_edges, device=g.device)
    keep_edges = perm[:num_keep_edges]
    
    # 获取保留的边的源节点和目标节点
    src, dst = g.edges()
    keep_src = src[keep_edges]
    keep_dst = dst[keep_edges]
    
    # 创建新图
    new_g = dgl.graph((keep_src, keep_dst), num_nodes=g.num_nodes())
    new_g = new_g.to(g.device)
    
    # 复制节点特征
    for key, value in g.ndata.items():
        new_g.ndata[key] = value
    
    # 复制保留的边特征
    if g.num_edges() > 0 and len(g.edata) > 0:
        for key, value in g.edata.items():
            new_g.edata[key] = value[keep_edges]
    
    return new_g


def add_edges(g, add_rate=0.1):
    """
    随机添加边到图中
    
    Args:
        g: DGL图对象
        add_rate: 边添加率（相对于现有边数）
    
    Returns:
        增强后的图
    """
    num_nodes = g.num_nodes()
    num_edges = g.num_edges()
    
    if num_nodes < 2:
        return g.clone()
    
    # 计算要添加的边数
    num_add_edges = int(num_edges * add_rate)
    
    if num_add_edges == 0:
        return g.clone()
    
    # 随机生成新边
    new_src = torch.randint(0, num_nodes, (num_add_edges,), device=g.device)
    new_dst = torch.randint(0, num_nodes, (num_add_edges,), device=g.device)
    
    # 移除自环
    mask = new_src != new_dst
    new_src = new_src[mask]
    new_dst = new_dst[mask]
    
    # 合并原有边和新边
    src, dst = g.edges()
    all_src = torch.cat([src, new_src])
    all_dst = torch.cat([dst, new_dst])
    
    # 创建新图
    new_g = dgl.graph((all_src, all_dst), num_nodes=num_nodes)
    new_g = new_g.to(g.device)
    
    # 复制节点特征
    for key, value in g.ndata.items():
        new_g.ndata[key] = value
    
    # 处理边特征：新边使用零向量或平均值
    if len(g.edata) > 0:
        for key, value in g.edata.items():
            edge_dim = value.shape[1] if len(value.shape) > 1 else 1
            if len(new_src) > 0:
                # 新边使用现有边特征的均值
                new_edge_feat = value.mean(dim=0).unsqueeze(0).repeat(len(new_src), 1)
                new_g.edata[key] = torch.cat([value, new_edge_feat], dim=0)
            else:
                new_g.edata[key] = value
    
    return new_g


def mask_features(g, mask_rate=0.3):
    """
    随机掩码节点特征
    
    Args:
        g: DGL图对象
        mask_rate: 特征掩码率
    
    Returns:
        增强后的图，掩码节点索引
    """
    new_g = g.clone()
    num_nodes = g.num_nodes()
    
    # 随机选择要掩码的节点
    perm = torch.randperm(num_nodes, device=g.device)
    num_mask_nodes = int(mask_rate * num_nodes)
    mask_nodes = perm[:num_mask_nodes]
    
    # 将选中节点的特征置零或替换为噪声
    if 'attr' in new_g.ndata:
        # 使用高斯噪声替代
        noise = torch.randn_like(new_g.ndata['attr'][mask_nodes]) * 0.1
        new_g.ndata['attr'][mask_nodes] = noise
    
    return new_g, mask_nodes


def drop_nodes(g, drop_rate=0.1):
    """
    随机丢弃节点（及其相关的边）
    
    Args:
        g: DGL图对象
        drop_rate: 节点丢弃率
    
    Returns:
        增强后的图
    """
    num_nodes = g.num_nodes()
    
    if num_nodes <= 1:
        return g.clone()
    
    # 随机选择要保留的节点
    num_keep_nodes = max(1, int(num_nodes * (1 - drop_rate)))
    perm = torch.randperm(num_nodes, device=g.device)
    keep_nodes = perm[:num_keep_nodes]
    
    # 创建子图
    new_g = dgl.node_subgraph(g, keep_nodes)
    
    return new_g


def augment_graph(g, aug_type='mixed', drop_edge_rate=0.2, drop_node_rate=0.1, 
                  mask_feat_rate=0.3, add_edge_rate=0.1):
    """
    对图进行增强
    
    Args:
        g: DGL图对象
        aug_type: 增强类型 ('drop_edge', 'mask_feat', 'drop_node', 'add_edge', 'mixed')
        drop_edge_rate: 边丢弃率
        drop_node_rate: 节点丢弃率
        mask_feat_rate: 特征掩码率
        add_edge_rate: 边添加率
    
    Returns:
        增强后的图
    """
    if aug_type == 'drop_edge':
        return drop_edges(g, drop_edge_rate)
    elif aug_type == 'mask_feat':
        aug_g, _ = mask_features(g, mask_feat_rate)
        return aug_g
    elif aug_type == 'drop_node':
        return drop_nodes(g, drop_node_rate)
    elif aug_type == 'add_edge':
        return add_edges(g, add_edge_rate)
    elif aug_type == 'mixed':
        # 混合增强：随机选择一种或组合多种
        aug_methods = []
        if random.random() > 0.5:
            aug_methods.append(('drop_edge', drop_edge_rate))
        if random.random() > 0.5:
            aug_methods.append(('mask_feat', mask_feat_rate))
        
        # 如果没有选中任何方法，至少使用一种
        if len(aug_methods) == 0:
            aug_methods.append(('drop_edge', drop_edge_rate))
        
        aug_g = g
        for method, rate in aug_methods:
            if method == 'drop_edge':
                aug_g = drop_edges(aug_g, rate)
            elif method == 'mask_feat':
                aug_g, _ = mask_features(aug_g, rate)
        
        return aug_g
    else:
        return g.clone()


# ==================== 对比学习模型 ====================

class ProjectionHead(nn.Module):
    """
    投影头：将编码器输出映射到对比学习空间
    """
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(ProjectionHead, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.activation = nn.PReLU()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class GRACEModel(nn.Module):
    """
    GRACE: Graph Contrastive Learning with Adaptive Augmentation
    
    基于对比学习的图自监督学习模型
    """
    def __init__(self, n_dim, e_dim, hidden_dim, n_layers, n_heads, activation,
                 feat_drop, negative_slope, residual, norm, 
                 proj_hidden_dim=None, proj_out_dim=None,
                 aug_type='mixed', drop_edge_rate_1=0.2, drop_edge_rate_2=0.3,
                 mask_feat_rate_1=0.2, mask_feat_rate_2=0.3,
                 tau=0.5, encoder_type='gat'):
        """
        Args:
            n_dim: 节点特征维度
            e_dim: 边特征维度
            hidden_dim: 隐藏层维度
            n_layers: 编码器层数
            n_heads: 注意力头数
            activation: 激活函数
            feat_drop: 特征dropout率
            negative_slope: LeakyReLU负斜率
            residual: 是否使用残差连接
            norm: 归一化方法
            proj_hidden_dim: 投影头隐藏层维度
            proj_out_dim: 投影头输出维度
            aug_type: 数据增强类型
            drop_edge_rate_1: 第一个视图的边丢弃率
            drop_edge_rate_2: 第二个视图的边丢弃率
            mask_feat_rate_1: 第一个视图的特征掩码率
            mask_feat_rate_2: 第二个视图的特征掩码率
            tau: 温度参数
            encoder_type: 编码器类型 ('gat' 或 'graphsage')
        """
        super(GRACEModel, self).__init__()
        
        self._output_hidden_size = hidden_dim
        self.aug_type = aug_type
        self.drop_edge_rate_1 = drop_edge_rate_1
        self.drop_edge_rate_2 = drop_edge_rate_2
        self.mask_feat_rate_1 = mask_feat_rate_1
        self.mask_feat_rate_2 = mask_feat_rate_2
        self.tau = tau
        
        # 投影头维度
        if proj_hidden_dim is None:
            proj_hidden_dim = hidden_dim
        if proj_out_dim is None:
            proj_out_dim = hidden_dim
        
        # 构建编码器
        assert hidden_dim % n_heads == 0
        enc_num_hidden = hidden_dim // n_heads
        enc_nhead = n_heads
        
        if encoder_type == 'gat':
            self.encoder = GAT(
                n_dim=n_dim,
                e_dim=e_dim,
                hidden_dim=enc_num_hidden,
                out_dim=enc_num_hidden,
                n_layers=n_layers,
                n_heads=enc_nhead,
                n_heads_out=enc_nhead,
                concat_out=True,
                activation=activation,
                feat_drop=feat_drop,
                attn_drop=0.0,
                negative_slope=negative_slope,
                residual=residual,
                norm=create_norm(norm),
                encoding=True,
            )
        elif encoder_type == 'graphsage':
            self.encoder = GraphSAGE(
                n_dim=n_dim,
                e_dim=e_dim,
                hidden_dim=enc_num_hidden,
                out_dim=enc_num_hidden,
                n_layers=n_layers,
                n_heads=enc_nhead,
                n_heads_out=enc_nhead,
                activation=activation,
                feat_drop=feat_drop,
                attn_drop=0.0,
                negative_slope=negative_slope,
                residual=residual,
                norm=create_norm(norm),
                concat_out=True,
                encoding=True,
            )
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")
        
        # 投影头
        self.projection_head = ProjectionHead(hidden_dim, proj_hidden_dim, proj_out_dim)
        
    @property
    def output_hidden_dim(self):
        return self._output_hidden_size
    
    def forward(self, g):
        """
        前向传播：生成两个增强视图并计算对比损失
        """
        loss = self.compute_loss(g)
        return loss
    
    def compute_loss(self, g):
        """
        计算对比损失
        """
        # 生成两个不同的增强视图
        g1 = augment_graph(g, self.aug_type, 
                          drop_edge_rate=self.drop_edge_rate_1,
                          mask_feat_rate=self.mask_feat_rate_1)
        g2 = augment_graph(g, self.aug_type,
                          drop_edge_rate=self.drop_edge_rate_2,
                          mask_feat_rate=self.mask_feat_rate_2)
        
        # 编码两个视图
        x1 = g1.ndata['attr'].to(g1.device)
        x2 = g2.ndata['attr'].to(g2.device)
        
        h1 = self.encoder(g1, x1)
        h2 = self.encoder(g2, x2)
        
        # 投影到对比学习空间
        z1 = self.projection_head(h1)
        z2 = self.projection_head(h2)
        
        # 计算对比损失
        loss = self.contrastive_loss(z1, z2)
        
        return loss
    
    def contrastive_loss(self, z1, z2):
        """
        NT-Xent (Normalized Temperature-scaled Cross Entropy) 对比损失
        
        Args:
            z1: 第一个视图的节点表示 (N, D)
            z2: 第二个视图的节点表示 (N, D)
        
        Returns:
            对比损失
        """
        # L2归一化
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        N = z1.size(0)
        
        # 计算所有节点对之间的相似度
        # z1 @ z2.T: (N, N)
        similarity_matrix = torch.mm(z1, z2.t()) / self.tau
        
        # 对角线上的元素是正样本对（同一节点在两个视图中的表示）
        # 其他元素是负样本对
        
        # 计算损失：对于每个节点，它与自己在另一个视图中的表示是正样本
        # 与其他所有节点的表示是负样本
        
        # 创建标签：对角线位置为正样本
        labels = torch.arange(N, device=z1.device)
        
        # 计算交叉熵损失（从z1到z2的方向）
        loss_12 = F.cross_entropy(similarity_matrix, labels)
        
        # 计算交叉熵损失（从z2到z1的方向）
        loss_21 = F.cross_entropy(similarity_matrix.t(), labels)
        
        # 总损失是两个方向的平均
        loss = (loss_12 + loss_21) / 2.0
        
        return loss
    
    def embed(self, g):
        """
        生成节点嵌入（用于下游任务）
        """
        x = g.ndata['attr'].to(g.device)
        h = self.encoder(g, x)
        return h
    
    @property
    def enc_params(self):
        return self.encoder.parameters()


def build_grace_model(args):
    """
    构建GRACE对比学习模型
    """
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    negative_slope = args.negative_slope
    n_dim = args.n_dim
    e_dim = args.e_dim
    
    # 对比学习特定参数
    tau = getattr(args, 'tau', 0.5)  # 温度参数
    aug_type = getattr(args, 'aug_type', 'mixed')  # 增强类型
    drop_edge_rate_1 = getattr(args, 'drop_edge_rate_1', 0.2)
    drop_edge_rate_2 = getattr(args, 'drop_edge_rate_2', 0.3)
    mask_feat_rate_1 = getattr(args, 'mask_feat_rate_1', 0.2)
    mask_feat_rate_2 = getattr(args, 'mask_feat_rate_2', 0.3)
    encoder_type = getattr(args, 'encoder_type', 'gat')
    
    model = GRACEModel(
        n_dim=n_dim,
        e_dim=e_dim,
        hidden_dim=num_hidden,
        n_layers=num_layers,
        n_heads=4,
        activation="prelu",
        feat_drop=0.1,
        negative_slope=negative_slope,
        residual=True,
        norm='BatchNorm',
        proj_hidden_dim=num_hidden,
        proj_out_dim=num_hidden,
        aug_type=aug_type,
        drop_edge_rate_1=drop_edge_rate_1,
        drop_edge_rate_2=drop_edge_rate_2,
        mask_feat_rate_1=mask_feat_rate_1,
        mask_feat_rate_2=mask_feat_rate_2,
        tau=tau,
        encoder_type=encoder_type
    )
    
    return model





