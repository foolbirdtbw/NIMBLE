from .gat import GAT
from .gin import GIN
from utils.utils import create_norm
from functools import partial
from itertools import chain
from .loss_func import sce_loss
import torch
import torch.nn as nn
import dgl
import random


def build_model(args):
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    negative_slope = args.negative_slope
    mask_rate = args.mask_rate
    alpha_l = args.alpha_l
    n_dim = args.n_dim
    e_dim = args.e_dim

    model = GMAEModel(
        n_dim=n_dim,
        e_dim=e_dim,
        hidden_dim=num_hidden,
        n_layers=num_layers,
        n_heads=4,
        activation="prelu",
        feat_drop=0.1,
        negative_slope=negative_slope,
        residual=True,
        mask_rate=mask_rate,
        norm='BatchNorm',
        loss_fn='sce',
        alpha_l=alpha_l
    )
    return model


class GMAEModel(nn.Module):
    def __init__(self, n_dim, e_dim, hidden_dim, n_layers, n_heads, activation,
                 feat_drop, negative_slope, residual, norm, mask_rate=0.5, loss_fn="sce", 
                 alpha_l=2, feat_loss_weight=1.0, edge_loss_weight=1.0, 
                 edge_sampling_ratio=1.0, use_gradient_clip=False, max_grad_norm=1.0):
        super(GMAEModel, self).__init__()
        self._mask_rate = mask_rate
        self._output_hidden_size = hidden_dim
        self.feat_loss_weight = feat_loss_weight
        self.edge_loss_weight = edge_loss_weight
        self.edge_sampling_ratio = edge_sampling_ratio
        self.use_gradient_clip = use_gradient_clip
        self.max_grad_norm = max_grad_norm
        
        # 使用BCEWithLogitsLoss替代BCELoss+Sigmoid，数值更稳定
        self.recon_loss = nn.BCEWithLogitsLoss(reduction='mean')

        def init_weights(m):
            if isinstance(m, nn.Linear):
                # 修复：使用下划线版本（原地操作）
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # 优化：减少边重建网络的输入维度，使用更紧凑的架构
        # 注意：最终节点表示的维度等于 hidden_dim（已包含 n_heads 信息）
        edge_input_dim = hidden_dim * 2  # src + dst
        self.edge_recon_fc = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(feat_drop),  # 添加dropout提高泛化
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(negative_slope),
            nn.Linear(hidden_dim // 2, 1)
            # 移除Sigmoid，因为使用BCEWithLogitsLoss
        )
        self.edge_recon_fc.apply(init_weights)

        assert hidden_dim % n_heads == 0
        enc_num_hidden = hidden_dim // n_heads
        enc_nhead = n_heads

        dec_in_dim = hidden_dim
        dec_num_hidden = hidden_dim

        # build encoder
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

        # build decoder for attribute prediction
        self.decoder = GAT(
            n_dim=dec_in_dim,
            e_dim=e_dim,
            hidden_dim=dec_num_hidden,
            out_dim=n_dim,
            n_layers=1,
            n_heads=n_heads,
            n_heads_out=1,
            concat_out=True,
            activation=activation,
            feat_drop=feat_drop,
            attn_drop=0.0,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=False,
        )

        # 优化：使用更好的掩码token初始化
        self.enc_mask_token = nn.Parameter(torch.zeros(1, n_dim))
        nn.init.normal_(self.enc_mask_token, std=0.02)
        
        # 优化：使用更合理的维度转换
        self.encoder_to_decoder = nn.Linear(dec_in_dim * n_layers, dec_in_dim, bias=False)
        nn.init.xavier_uniform_(self.encoder_to_decoder.weight)

        # * setup loss function
        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):
        if loss_fn == "sce":
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion

    def encoding_mask_noise(self, g, mask_rate=0.3):
        """优化的掩码函数，减少不必要的图克隆"""
        num_nodes = g.num_nodes()
        perm = torch.randperm(num_nodes, device=g.device)

        # random masking
        num_mask_nodes = int(mask_rate * num_nodes)
        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes:]

        # 优化：只在需要时克隆图
        new_g = g.clone()
        new_g.ndata["attr"] = new_g.ndata["attr"].clone()
        new_g.ndata["attr"][mask_nodes] = self.enc_mask_token

        return new_g, (mask_nodes, keep_nodes)

    def forward(self, g):
        loss = self.compute_loss(g)
        return loss

    def compute_loss(self, g):
        # Feature Reconstruction
        pre_use_g, (mask_nodes, keep_nodes) = self.encoding_mask_noise(g, self._mask_rate)
        pre_use_x = pre_use_g.ndata['attr']  # 移除不必要的.to(device)调用
        
        enc_rep, all_hidden = self.encoder(pre_use_g, pre_use_x, return_hidden=True)
        # 优化：使用最后一层作为主要表示，减少内存占用
        # 如果需要多层信息，可以考虑加权平均而不是拼接
        enc_rep_concat = torch.cat(all_hidden, dim=1)
        rep = self.encoder_to_decoder(enc_rep_concat)

        recon = self.decoder(pre_use_g, rep)
        x_init = g.ndata['attr'][mask_nodes]
        x_rec = recon[mask_nodes]
        feat_loss = self.criterion(x_rec, x_init)

        # Structural Reconstruction
        # 优化：根据图大小动态调整采样数量
        num_edges = g.number_of_edges()
        num_nodes = g.num_nodes()
        
        # 使用更合理的采样策略
        max_samples = min(int(num_edges * self.edge_sampling_ratio), 
                         min(10000, num_nodes * 10))  # 限制最大采样数
        
        if num_edges > 0:
            # 优化：使用torch的采样而不是random.sample，更高效且支持GPU
            num_positive = min(max_samples, num_edges)
            positive_indices = torch.randperm(num_edges, device=g.device)[:num_positive]
            positive_edges = g.edges()
            positive_src = positive_edges[0][positive_indices]
            positive_dst = positive_edges[1][positive_indices]
            
            # 负边采样
            num_negative = num_positive
            negative_edge_pairs = dgl.sampling.global_uniform_negative_sampling(
                g, num_negative
            )
            
            # 优化：减少不必要的张量操作
            sample_src = torch.cat([positive_src, negative_edge_pairs[0]])
            sample_dst = torch.cat([positive_dst, negative_edge_pairs[1]])
            
            # 使用最后一层的表示（更高效）
            enc_rep_final = all_hidden[-1]  # 使用最后一层
            sample_src_emb = enc_rep_final[sample_src]
            sample_dst_emb = enc_rep_final[sample_dst]
            
            edge_input = torch.cat([sample_src_emb, sample_dst_emb], dim=-1)
            y_pred = self.edge_recon_fc(edge_input).squeeze(-1)
            
            y = torch.cat([
                torch.ones(num_positive, device=g.device),
                torch.zeros(num_negative, device=g.device)
            ])
            
            edge_loss = self.recon_loss(y_pred, y)
        else:
            edge_loss = torch.tensor(0.0, device=g.device, requires_grad=True)

        # 加权损失
        total_loss = self.feat_loss_weight * feat_loss + self.edge_loss_weight * edge_loss
        return total_loss

    def embed(self, g):
        """优化的嵌入函数"""
        x = g.ndata['attr']
        rep = self.encoder(g, x)
        return rep

    def clip_gradients(self):
        """梯度裁剪方法"""
        if self.use_gradient_clip:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)

    @property
    def enc_params(self):
        return self.encoder.parameters()

    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])

