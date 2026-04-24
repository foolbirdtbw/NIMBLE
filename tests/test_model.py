import pytest
import torch
import dgl
import networkx as nx
from model.autoencoder import build_model


class FakeArgs:
    def __init__(self, n_dim, e_dim, num_hidden=64, num_layers=3,
                 negative_slope=0.2, mask_rate=0.5, alpha_l=3,
                 optimizer="adam", lr=0.001, weight_decay=5e-4):
        self.n_dim = n_dim
        self.e_dim = e_dim
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.negative_slope = negative_slope
        self.mask_rate = mask_rate
        self.alpha_l = alpha_l


def make_dummy_graph(n_nodes, n_dim, e_dim, device="cpu"):
    g = dgl.graph(([0], [1]))
    src = torch.randint(0, n_nodes, (n_nodes,))
    dst = torch.randint(0, n_nodes, (n_nodes,))
    g = dgl.graph((src, dst), num_nodes=n_nodes)
    g.ndata["attr"] = torch.randn(n_nodes, n_dim)
    g.edata["attr"] = torch.randn(g.number_of_edges(), e_dim)
    return g.to(device)


class TestModelBuild:
    def test_build_model_succeeds(self):
        args = FakeArgs(n_dim=10, e_dim=5)
        model = build_model(args)
        assert model is not None


class TestModelForward:
    def test_forward_batched_mode(self):
        args = FakeArgs(n_dim=10, e_dim=5)
        model = build_model(args)
        model.eval()
        g = make_dummy_graph(20, n_dim=10, e_dim=5)
        loss = model(g)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0

    def test_embed_returns_correct_shape(self):
        args = FakeArgs(n_dim=10, e_dim=5, num_hidden=64, num_layers=3)
        model = build_model(args)
        model.eval()
        g = make_dummy_graph(20, n_dim=10, e_dim=5)
        with torch.no_grad():
            rep = model.embed(g)
        assert rep.shape[0] == g.num_nodes()
        assert rep.shape[1] == args.num_hidden
