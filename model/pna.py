import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import PNAConv
from utils.utils import create_activation

class PNA(nn.Module):
    def __init__(self,
                 n_dim,
                 e_dim,
                 hidden_dim,
                 out_dim,
                 n_layers,
                 aggregators=['mean', 'min', 'max', 'std'],
                 scalers=['identity', 'amplification', 'attenuation'],
                 activation='relu',
                 feat_drop=0.0,
                 edge_drop=0.0,
                 residual=False,
                 norm=None,
                 concat_out=False,
                 encoding=False):
        super(PNA, self).__init__()
        self.out_dim = out_dim
        self.n_layers = n_layers
        self.pna_layers = nn.ModuleList()
        self.concat_out = concat_out

        last_activation = create_activation(activation) if encoding else None
        last_residual = (encoding and residual)
        last_norm = norm if encoding else None

        if self.n_layers == 1:
            self.pna_layers.append(PNAConv(
                in_size=n_dim,
                out_size=out_dim,
                aggregators=aggregators,
                scalers=scalers,
                edge_feat_size=e_dim,
                dropout=feat_drop,
                residual=last_residual,
                delta=1.0
            ))
        else:
            self.pna_layers.append(PNAConv(
                in_size=n_dim,
                out_size=hidden_dim,
                aggregators=aggregators,
                scalers=scalers,
                edge_feat_size=e_dim,
                dropout=feat_drop,
                residual=residual,
                delta=1.0
            ))
            
            for _ in range(1, self.n_layers - 1):
                self.pna_layers.append(PNAConv(
                    in_size=hidden_dim,
                    out_size=hidden_dim,
                    aggregators=aggregators,
                    scalers=scalers,
                    edge_feat_size=e_dim,
                    dropout=feat_drop,
                    residual=residual,
                    delta=1.0
                ))
                
            self.pna_layers.append(PNAConv(
                in_size=hidden_dim,
                out_size=out_dim,
                aggregators=aggregators,
                scalers=scalers,
                edge_feat_size=e_dim,
                dropout=feat_drop,
                residual=last_residual,
                delta=1.0
            ))

        self.activation = create_activation(activation)
        self.feat_drop = nn.Dropout(feat_drop)
        self.edge_drop = nn.Dropout(edge_drop)
        self.head = nn.Identity()

    def forward(self, g, input_feature, return_hidden=False):
        h = input_feature
        hidden_list = []
        
        for layer in range(self.n_layers):
            h = self.feat_drop(h)
            h = self.pna_layers[layer](g, h, edge_feat=g.edata['attr'])
            if layer < self.n_layers - 1:
                h = self.activation(h)
            hidden_list.append(h)
            
        if return_hidden:
            return self.head(h), hidden_list
        else:
            return self.head(h)

    def reset_classifier(self, num_classes):
        self.head = nn.Linear(self.out_dim, num_classes)

