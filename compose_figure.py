import os
from graphviz import Digraph


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def build_combined_figure() -> Digraph:
    dot = Digraph('MAGIC', filename='magic_architecture', format='svg')
    dot.attr(rankdir='LR', fontsize='12', labelloc='t', label='MAGIC: Denoising GraphSAGE Architecture for Provenance-based IDS')
    dot.attr('node', shape='box', style='rounded', fontsize='11')

    # (a) Training
    with dot.subgraph(name='cluster_a') as a:
        a.attr(label='(a) Self-Supervised Training', style='rounded')
        a.node('A_logs', 'System/Audit Logs')
        a.node('A_graph', 'Provenance Graph\n(typed nodes/edges)')
        a.node('A_feat', "One-hot attrs\n g.ndata['attr'], g.edata['attr']", color='blue')
        a.node('A_noise', 'Denoising: add Gaussian noise\n(to a subset of nodes)', color='orange')
        a.node('A_enc', 'Encoder: GraphSAGE (L layers)\nmsg = W_neigh*h_src + W_edge*e_attr\nagg = mean/max/sum + residual/norm', color='green')
        a.node('A_concat', 'Concat per-layer enc_rep = cat(h^1..h^L)', color='green')
        a.node('A_lin', 'Linear: encoder_to_decoder', color='green')
        a.node('A_dec', 'Decoder: GraphSAGE (1 layer)\nReconstruct node attrs', color='green')
        a.node('A_sce', 'SCE loss\n(noisy nodes only)', shape='oval', color='orange')
        a.node('A_edge_head', 'Edge Head: MLP([enc_u; enc_v])\nSigmoid', color='green')
        a.node('A_bce', 'BCE loss\n(pos/neg edge sampling)', shape='oval', color='orange')
        a.node('A_total', 'Total Loss = SCE + BCE', shape='oval')

        a.edges([('A_logs','A_graph'), ('A_graph','A_feat'), ('A_feat','A_noise'), ('A_noise','A_enc'), ('A_enc','A_concat'), ('A_concat','A_lin'), ('A_lin','A_dec'), ('A_dec','A_sce'), ('A_sce','A_total')])
        a.edges([('A_concat','A_edge_head'), ('A_edge_head','A_bce'), ('A_bce','A_total')])

    # (b) Inference / Evaluation
    with dot.subgraph(name='cluster_b') as b:
        b.attr(label='(b) Inference / Evaluation', style='rounded')
        b.node('B_feat', "One-hot attrs\n g.ndata['attr'], g.edata['attr']", color='blue')
        b.node('B_enc', 'Encoder (frozen): GraphSAGE', color='green')
        b.node('B_hfinal', 'Node embeddings h_final\n(N x hidden_dim)', color='purple')
        b.node('B_pool', 'Pooling\n- StreamSpot: global\n- Wget: type-wise concat', color='purple')
        b.node('B_graph_vec', 'Graph vector', color='purple')
        b.node('B_node_vec', 'Node-level vectors', color='purple')
        b.node('B_det', 'Outlier detectors\nKNN / IForest / LOF / OCSVM', color='purple')
        b.node('B_out', 'Scores / Alerts', shape='oval')

        b.edges([('B_feat','B_enc'), ('B_enc','B_hfinal'), ('B_hfinal','B_pool'), ('B_pool','B_graph_vec'), ('B_graph_vec','B_det'), ('B_det','B_out')])
        b.edges([('B_hfinal','B_node_vec'), ('B_node_vec','B_det')])

    # (c) Module Class Diagram (simplified)
    with dot.subgraph(name='cluster_c') as c:
        c.attr(label='(c) Module Class Diagram', style='rounded')
        c.node('C_gmae', 'GMAEModel\n- noise_rate: float\n- noise_std: float\n- encoder: GraphSAGE\n- decoder: GraphSAGE\n- encoder_to_decoder: Linear\n- edge_recon_fc: MLP\n- recon_loss: BCELoss\n- criterion: sce_loss\n+ forward(g)\n+ compute_loss(g)\n+ encoding_denoising(g)\n+ embed(g)\n+ enc_params() / dec_params()', color='black')
        c.node('C_sage', 'GraphSAGE\n- layers: [GraphSAGELayer]\n+ forward(g, x, return_hidden)', color='black')
        c.node('C_layer', 'GraphSAGELayer\nmsg = W_neigh*h_src + W_edge*e_attr\nagg = mean/max/sum\nresidual / norm / activation', color='black')
        c.edge('C_gmae','C_sage', label='uses (encoder/decoder)')
        c.edge('C_sage','C_layer', label='stacked')

    return dot


def main():
    out_dir = os.path.join('figs')
    ensure_dir(out_dir)
    dot = build_combined_figure()
    # Render SVG
    svg_path = dot.render(filename=os.path.join(out_dir, 'magic_architecture'), format='svg', cleanup=True)
    print(f"Saved: {svg_path}")
    # Also render PDF
    pdf_path = dot.render(filename=os.path.join(out_dir, 'magic_architecture'), format='pdf', cleanup=True)
    print(f"Saved: {pdf_path}")


if __name__ == '__main__':
    main()











