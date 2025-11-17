import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn
from dgl.utils import expand_as_pair
from utils.utils import create_activation, create_norm


class GraphTransformer(nn.Module):
    """
    Graph Transformer网络，使用全局注意力机制替代GAT的局部注意力
    适合异常检测任务，能够捕获长距离依赖关系
    """
    def __init__(self,
                 n_dim,
                 e_dim,
                 hidden_dim,
                 out_dim,
                 n_layers,
                 n_heads,
                 n_heads_out,
                 activation,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual,
                 norm,
                 concat_out=False,
                 encoding=False):
        super(GraphTransformer, self).__init__()
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.concat_out = concat_out
        
        self.layers = nn.ModuleList()
        last_activation = create_activation(activation) if encoding else None
        last_residual = (encoding and residual)
        last_norm = norm if encoding else None
        
        # 输入投影层
        # 输出维度应该是 hidden_dim * n_heads（用于第一层）
        self.input_proj = nn.Linear(n_dim, hidden_dim * n_heads)
        
        # 构建Transformer层
        # 注意：输入投影层输出 hidden_dim * n_heads，所以第一层的输入维度应该是这个
        if n_layers == 1:
            # 单层情况：输入是 hidden_dim * n_heads，输出是 out_dim * n_heads_out
            self.layers.append(GraphTransformerLayer(
                hidden_dim * n_heads, e_dim, out_dim, n_heads_out,
                feat_drop, attn_drop, negative_slope,
                last_residual, norm=last_norm, activation=last_activation,
                concat_out=concat_out
            ))
        else:
            # 第一层：输入是 hidden_dim * n_heads（来自input_proj）
            self.layers.append(GraphTransformerLayer(
                hidden_dim * n_heads, e_dim, hidden_dim, n_heads,
                feat_drop, attn_drop, negative_slope,
                residual, create_activation(activation),
                norm=norm, concat_out=True
            ))
            # 中间层
            for _ in range(1, n_layers - 1):
                self.layers.append(GraphTransformerLayer(
                    hidden_dim * n_heads, e_dim, hidden_dim, n_heads,
                    feat_drop, attn_drop, negative_slope,
                    residual, create_activation(activation),
                    norm=norm, concat_out=True
                ))
            # 输出层
            self.layers.append(GraphTransformerLayer(
                hidden_dim * n_heads, e_dim, out_dim, n_heads_out,
                feat_drop, attn_drop, negative_slope,
                last_residual, last_activation, norm=last_norm,
                concat_out=concat_out
            ))
        
        self.head = nn.Identity()
    
    def forward(self, g, input_feature, return_hidden=False):
        h = self.input_proj(input_feature)  # (N, hidden_dim * n_heads)
        
        hidden_list = []
        for layer in self.layers:
            h = layer(g, h)
            # 保存隐藏状态（展平后的）
            if return_hidden:
                hidden_list.append(h)
        
        if return_hidden:
            return self.head(h), hidden_list
        else:
            return self.head(h)


class GraphTransformerLayer(nn.Module):
    """
    单层Graph Transformer，结合节点和边的注意力机制
    """
    def __init__(self,
                 hidden_dim,
                 e_dim,
                 out_dim,
                 n_heads,
                 feat_drop=0.0,
                 attn_drop=0.0,
                 negative_slope=0.2,
                 residual=False,
                 activation=None,
                 norm=None,
                 concat_out=True):
        super(GraphTransformerLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.head_dim = out_dim
        self.concat_out = concat_out
        
        # 自注意力层
        self.self_attn = MultiHeadAttention(
            hidden_dim, out_dim, n_heads, attn_drop, negative_slope
        )
        
        # 边特征投影
        self.edge_proj = nn.Linear(e_dim, n_heads)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(out_dim * n_heads if concat_out else out_dim,
                     out_dim * n_heads * 2 if concat_out else out_dim * 2),
            nn.GELU(),
            nn.Dropout(feat_drop),
            nn.Linear(out_dim * n_heads * 2 if concat_out else out_dim * 2,
                     out_dim * n_heads if concat_out else out_dim)
        )
        
        # Dropout和归一化
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        
        # 残差连接
        if residual:
            if hidden_dim != (out_dim * n_heads if concat_out else out_dim):
                self.res_fc = nn.Linear(
                    hidden_dim, out_dim * n_heads if concat_out else out_dim,
                    bias=False
                )
            else:
                self.res_fc = nn.Identity()
        else:
            self.register_buffer('res_fc', None)
        
        # 归一化
        # norm1的输入维度是hidden_dim（可能是 hidden_dim * n_heads）
        self.norm1 = nn.LayerNorm(hidden_dim) if norm else nn.Identity()
        self.norm2 = nn.LayerNorm(out_dim * n_heads if concat_out else out_dim) if norm else nn.Identity()
        
        self.activation = activation
        self.reset_parameters()
    
    def reset_parameters(self):
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_uniform_(self.res_fc.weight)
    
    def forward(self, g, h):
        """
        h: (N, hidden_dim * n_heads) 或 (N, in_dim)
        """
        # 保存残差输入
        h_residual = h
        
        # 归一化
        h_norm = self.norm1(h_residual)
        
        # 自注意力（输入是展平的）
        attn_out = self.self_attn(g, h_norm)
        
        # 残差连接和dropout
        if self.res_fc is not None:
            attn_out = attn_out + self.res_fc(h_residual)
        else:
            # 维度匹配时直接相加
            if attn_out.shape == h_residual.shape:
                attn_out = attn_out + h_residual
        attn_out = self.feat_drop(attn_out)
        
        # 前馈网络
        ffn_input = self.norm2(attn_out)
        ffn_out = self.ffn(ffn_input)
        ffn_out = ffn_out + attn_out  # 残差连接
        ffn_out = self.feat_drop(ffn_out)
        
        # 激活函数
        if self.activation:
            ffn_out = self.activation(ffn_out)
        
        return ffn_out


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制，支持边特征
    """
    def __init__(self, hidden_dim, out_dim, n_heads, attn_drop, negative_slope):
        super(MultiHeadAttention, self).__init__()
        self.hidden_dim = hidden_dim  # 输入维度（可能是 hidden_dim * n_heads）
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.head_dim = out_dim
        self.scale = (out_dim) ** -0.5
        
        # 输入维度可能是 hidden_dim * n_heads（如果来自上一层）或 hidden_dim（如果是第一层）
        # 为了统一处理，我们假设输入已经是 hidden_dim * n_heads 的格式
        # 需要先reshape或直接使用
        self.in_dim = hidden_dim
        
        self.q_proj = nn.Linear(self.in_dim, out_dim * n_heads, bias=False)
        self.k_proj = nn.Linear(self.in_dim, out_dim * n_heads, bias=False)
        self.v_proj = nn.Linear(self.in_dim, out_dim * n_heads, bias=False)
        self.o_proj = nn.Linear(out_dim * n_heads, out_dim * n_heads, bias=False)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.o_proj.weight)
    
    def forward(self, g, h):
        """
        h: (N, hidden_dim * n_heads) 或 (N, in_dim)
        """
        N = h.size(0)
        
        # 投影到Q, K, V
        q = self.q_proj(h).view(N, self.n_heads, self.out_dim)
        k = self.k_proj(h).view(N, self.n_heads, self.out_dim)
        v = self.v_proj(h).view(N, self.n_heads, self.out_dim)
        
        with g.local_scope():
            # 设置节点特征
            g.ndata['q'] = q
            g.ndata['k'] = k
            g.ndata['v'] = v
            
            # 计算注意力分数
            # 使用边特征增强注意力（暂时不使用，避免数值不稳定）
            # 如果需要边特征，应该使用可学习的投影层
            # if 'attr' in g.edata:
            #     edge_attr = g.edata['attr']  # (E, e_dim)
            #     # 将边特征投影到注意力分数（需要可学习的参数）
            #     edge_attn = torch.sum(edge_attr.unsqueeze(1) * 
            #                          torch.randn(1, self.n_heads, edge_attr.size(-1), 
            #                                     device=edge_attr.device) * 0.1, dim=-1)
            #     g.edata['edge_attn'] = edge_attn.unsqueeze(-1)  # (E, n_heads, 1)
            
            # 计算注意力：Q @ K^T
            g.apply_edges(fn.u_dot_v('q', 'k', 'attn'))
            attn = g.edata['attn']  # (E, n_heads, 1)
            
            # 加入边特征
            if 'edge_attn' in g.edata:
                attn = attn + g.edata['edge_attn']
            
            # Scale和LeakyReLU
            attn = attn * self.scale
            attn = self.leaky_relu(attn)
            
            # 数值稳定性：防止NaN
            attn = torch.clamp(attn, min=-50, max=50)  # 限制范围防止溢出
            
            # Softmax归一化
            g.edata['attn'] = self.attn_drop(attn)
            
            # 消息传递：加权求和V
            g.update_all(fn.u_mul_e('v', 'attn', 'm'), fn.sum('m', 'h'))
            out = g.ndata['h']  # (N, n_heads, out_dim)
            
            # 输出投影
            out = out.flatten(1)  # (N, n_heads * out_dim)
            out = self.o_proj(out)
            
            return out

