"""Generate all figures for the paper."""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
import os
import sys
sys.path.insert(0, '.')
from utils.loaddata import load_entity_level_dataset, load_metadata
from model.autoencoder import build_model
from utils.utils import set_random_seed
from utils.config import get_dataset_defaults
import argparse
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 11,
})

os.makedirs('paper/figures', exist_ok=True)

# ─── shared constants ───
MAX_TRAIN = 50000
SEED = 42
COLORS = {'emb': '#1f77b4', 'struct': '#ff7f0e', 'combined': '#2ca02c'}


def compute_structural_features(g):
    features = []
    in_degrees = g.in_degrees().float().unsqueeze(1)
    features.append((in_degrees - in_degrees.mean()) / (in_degrees.std() + 1e-9))
    out_degrees = g.out_degrees().float().unsqueeze(1)
    features.append((out_degrees - out_degrees.mean()) / (out_degrees.std() + 1e-9))
    log_in = torch.log1p(in_degrees)
    features.append((log_in - log_in.mean()) / (log_in.std() + 1e-9))
    log_out = torch.log1p(out_degrees)
    features.append((log_out - log_out.mean()) / (log_out.std() + 1e-9))
    ratio = in_degrees / (out_degrees + 1)
    features.append((ratio - ratio.mean()) / (ratio.std() + 1e-9))
    return torch.cat(features, dim=1)


def collect_data(dataset_name, device):
    metadata = load_metadata(dataset_name)
    n_train = metadata['n_train']
    n_test = metadata['n_test']
    malicious_list, _ = metadata['malicious']
    malicious_set = set(malicious_list)

    defaults = get_dataset_defaults(dataset_name)
    args = argparse.Namespace()
    args.num_hidden = defaults.get('num_hidden', 64)
    args.num_layers = defaults.get('num_layers', 3)
    args.negative_slope = 0.2
    args.mask_rate = 0.5
    args.alpha_l = 3
    args.n_dim = metadata['node_feature_dim']
    args.e_dim = metadata['edge_feature_dim']

    model = build_model(args)
    model = model.to(device)

    ckpt_paths = [
        f"./checkpoints/checkpoint-{dataset_name}-standard.pt",
        f"./checkpoints/checkpoint-{dataset_name}.pt",
    ]
    for cp in ckpt_paths:
        try:
            model.load_state_dict(torch.load(cp, map_location=device), strict=False)
            print(f"Loaded {cp}")
            break
        except FileNotFoundError:
            pass

    model.eval()
    skip_benign = 0
    node_offset = 0
    all_labels = []
    filter_mask = []

    x_train_emb = []
    x_train_struct = []
    x_test_emb = []
    x_test_struct = []

    with torch.no_grad():
        for i in range(n_train):
            g = load_entity_level_dataset(dataset_name, 'train', i).to(device)
            x_train_emb.append(model.embed(g).cpu())
            x_train_struct.append(compute_structural_features(g).cpu())
            del g

        x_train_emb = torch.cat(x_train_emb, dim=0)
        x_train_struct = torch.cat(x_train_struct, dim=0)

        for i in range(n_test):
            g = load_entity_level_dataset(dataset_name, 'test', i).to(device)
            n_nodes = g.num_nodes()
            if i != n_test - 1:
                skip_benign += n_nodes
            node_emb = model.embed(g).cpu()
            struct_feat = compute_structural_features(g).cpu()
            x_test_emb.append(node_emb)
            x_test_struct.append(struct_feat)

            for j in range(n_nodes):
                global_id = node_offset + j
                is_attack = global_id in malicious_set
                keep = global_id >= skip_benign or is_attack
                all_labels.append(1.0 if is_attack else 0.0)
                filter_mask.append(keep)

            node_offset += n_nodes
            del g

        x_test_emb = torch.cat(x_test_emb, dim=0)
        x_test_struct = torch.cat(x_test_struct, dim=0)

    labels = np.array(all_labels)
    mask = np.array(filter_mask)
    x_test_emb = x_test_emb[mask]
    x_test_struct = x_test_struct[mask]
    labels = labels[mask]

    return {
        'x_train_emb': x_train_emb.numpy(),
        'x_test_emb': x_test_emb.numpy(),
        'x_train_struct': x_train_struct.numpy(),
        'x_test_struct': x_test_struct.numpy(),
        'labels': labels,
    }


def _compute_scores(x_train_emb, x_train_struct, x_test_emb, x_test_struct, labels, ds_name):
    """Compute KNN anomaly scores for all 3 modes. Subsamples train to MAX_TRAIN with same indices."""
    rng = np.random.RandomState(SEED)
    n_nbrs = 200 if ds_name == 'cadets' else 10

    # Subsample training data — SAME indices for emb and struct
    if x_train_emb.shape[0] > MAX_TRAIN:
        idx_s = rng.choice(x_train_emb.shape[0], MAX_TRAIN, replace=False)
        x_tr_emb = x_train_emb[idx_s]
        x_tr_struct = x_train_struct[idx_s]
    else:
        x_tr_emb = x_train_emb
        x_tr_struct = x_train_struct

    # ── Embedding only ──
    mean_e = x_tr_emb.mean(axis=0)
    std_e = x_tr_emb.std(axis=0) + 1e-6
    x_train_norm = (x_tr_emb - mean_e) / std_e
    x_test_norm = (x_test_emb - mean_e) / std_e
    nbrs = NearestNeighbors(n_neighbors=n_nbrs, n_jobs=-1)
    nbrs.fit(x_train_norm)
    dist_e, _ = nbrs.kneighbors(x_test_norm, n_neighbors=n_nbrs)
    scores_e = dist_e.mean(axis=1) / dist_e.mean()

    # ── Structural only ──
    mean_s = x_tr_struct.mean(axis=0)
    std_s = x_tr_struct.std(axis=0) + 1e-6
    x_train_norm_s = (x_tr_struct - mean_s) / std_s
    x_test_norm_s = (x_test_struct - mean_s) / std_s
    nbrs_s = NearestNeighbors(n_neighbors=n_nbrs, n_jobs=-1)
    nbrs_s.fit(x_train_norm_s)
    dist_s, _ = nbrs_s.kneighbors(x_test_norm_s, n_neighbors=n_nbrs)
    scores_s = dist_s.mean(axis=1) / dist_s.mean()

    # ── Combined ──
    x_train_c = np.concatenate([x_tr_emb, x_tr_struct], axis=1)
    x_test_c = np.concatenate([x_test_emb, x_test_struct], axis=1)
    mean_c = x_train_c.mean(axis=0)
    std_c = x_train_c.std(axis=0) + 1e-6
    x_train_norm_c = (x_train_c - mean_c) / std_c
    x_test_norm_c = (x_test_c - mean_c) / std_c
    nbrs_c = NearestNeighbors(n_neighbors=n_nbrs, n_jobs=-1)
    nbrs_c.fit(x_train_norm_c)
    dist_c, _ = nbrs_c.kneighbors(x_test_norm_c, n_neighbors=n_nbrs)
    scores_c = dist_c.mean(axis=1) / dist_c.mean()

    return scores_e, scores_s, scores_c


def generate_roc_curves(datasets_data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    dataset_names = ['cadets', 'trace', 'theia']

    for idx, ds_name in enumerate(dataset_names):
        ax = axes[idx]
        data = datasets_data[ds_name]
        scores = _compute_scores(
            data['x_train_emb'], data['x_train_struct'],
            data['x_test_emb'], data['x_test_struct'],
            data['labels'], ds_name)
        labels = data['labels']

        for scores_arr, color, label in zip(scores, COLORS.values(), ['Embedding only', 'Structural only', 'Combined']):
            fpr, tpr, _ = roc_curve(labels, scores_arr)
            auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{label} (AUC={auc_val:.4f})')

        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'{ds_name.capitalize()}', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('paper/figures/roc_curves.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('paper/figures/roc_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved ROC curves")


def generate_pr_curves(datasets_data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    dataset_names = ['cadets', 'trace', 'theia']

    for idx, ds_name in enumerate(dataset_names):
        ax = axes[idx]
        data = datasets_data[ds_name]
        scores = _compute_scores(
            data['x_train_emb'], data['x_train_struct'],
            data['x_test_emb'], data['x_test_struct'],
            data['labels'], ds_name)
        labels = data['labels']

        for scores_arr, color, label in zip(scores, COLORS.values(), ['Embedding only', 'Structural only', 'Combined']):
            prec, rec, _ = precision_recall_curve(labels, scores_arr)
            ap = average_precision_score(labels, scores_arr)
            ax.plot(rec, prec, color=color, linewidth=2, label=f'{label} (AP={ap:.4f})')

        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'{ds_name.capitalize()}', fontsize=13, fontweight='bold')
        ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('paper/figures/pr_curves.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('paper/figures/pr_curves.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved PR curves")


def generate_feature_boxplots(datasets_data):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    dataset_names = ['cadets', 'trace', 'theia']
    ds_colors = {'cadets': '#1f77b4', 'trace': '#2ca02c', 'theia': '#ff7f0e'}
    feat_indices = [0, 1]
    feat_labels = ['In-degree (Z-score)', 'Out-degree (Z-score)']

    for row, feat_idx in enumerate(feat_indices):
        for col, ds_name in enumerate(dataset_names):
            ax = axes[row, col]
            data = datasets_data[ds_name]
            x_struct = data['x_test_struct']
            labels = data['labels']

            benign_vals = x_struct[labels == 0, feat_idx]
            attack_vals = x_struct[labels == 1, feat_idx]

            if len(benign_vals) > 2000:
                rng = np.random.RandomState(42)
                benign_vals = benign_vals[rng.choice(len(benign_vals), 2000, replace=False)]
            if len(attack_vals) > 2000:
                rng = np.random.RandomState(42)
                attack_vals = attack_vals[rng.choice(len(attack_vals), 2000, replace=False)]

            parts = ax.boxplot([benign_vals, attack_vals], labels=['Benign', 'Attack'],
                               patch_artist=True, widths=0.5,
                               flierprops=dict(marker='o', markersize=2, alpha=0.3))

            for patch, color in zip(parts['boxes'], [ds_colors[ds_name], '#d62728']):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)

            auc_struct = 0.0
            try:
                auc_struct = roc_auc_score(labels, x_struct[:, feat_idx])
            except:
                pass

            ax.set_title(f'{ds_name.capitalize()}\n(AUC={auc_struct:.3f})', fontsize=12, fontweight='bold')
            ax.set_ylabel(feat_labels[row], fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('paper/figures/feature_distributions.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('paper/figures/feature_distributions.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved feature boxplots")


def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')

    blue = '#1f77b4'
    green = '#2ca02c'
    orange = '#ff7f0e'
    gray = '#7f7f7f'
    light_blue = '#d6e8f7'
    light_green = '#d4edda'
    light_orange = '#fff3cd'

    # Layer 1: Input
    ax.text(6, 9.3, 'Provenance Graph Input', fontsize=14, fontweight='bold', ha='center', color='#333')
    rect_input = plt.Rectangle((1, 8.0), 10, 1.2, facecolor=light_blue, edgecolor=blue, linewidth=1.5, alpha=0.7)
    ax.add_patch(rect_input)
    ax.text(6, 8.8, r'$G = (V, E, X, E_f)$   Nodes: Process / File / Network   |   Edges: Read / Write / Create / Connect',
            fontsize=11, ha='center', va='center')
    ax.annotate('', xy=(6, 7.2), xytext=(6, 8.0),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # Layer 2: Dual Branch
    ax.text(6, 7.0, 'Feature Extraction (Inference Stage)', fontsize=14, fontweight='bold', ha='center', color='#333')

    # Left branch: GMAE
    rect_gmae = plt.Rectangle((0.5, 3.5), 5.2, 3.2, facecolor=light_green, edgecolor=green, linewidth=1.5, alpha=0.5)
    ax.add_patch(rect_gmae)
    ax.text(3.1, 6.5, 'GMAE Embedding', fontsize=12, fontweight='bold', ha='center', color=green)

    y_offset = 6.1
    for label_text in ['[Mask]  Random Feature Masking (rate=0.5)',
                       'Encoder: 3-layer Edge-aware GAT',
                       r'Node Embedding  $z_i \in \mathbb{R}^{64}$']:
        box = plt.Rectangle((1.2, y_offset - 0.45), 3.8, 0.55, facecolor='white', edgecolor=green,
                            linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(3.1, y_offset - 0.175, label_text, fontsize=10, ha='center', va='center')
        y_offset -= 0.65

    # Right branch: Structural
    rect_struct = plt.Rectangle((6.3, 3.5), 5.2, 3.2, facecolor=light_orange, edgecolor=orange, linewidth=1.5, alpha=0.5)
    ax.add_patch(rect_struct)
    ax.text(8.9, 6.5, 'Structural Feature Extraction', fontsize=12, fontweight='bold', ha='center', color=orange)

    struct_features = [
        r'$d_{\mathrm{in}}(v)$  In-degree',
        r'$d_{\mathrm{out}}(v)$  Out-degree',
        r'$\log(1 + d_{\mathrm{in}})$  Log In-degree',
        r'$\log(1 + d_{\mathrm{out}})$  Log Out-degree',
        r'$d_{\mathrm{in}}/(d_{\mathrm{out}}+1)$  Degree Ratio',
    ]
    for i, feat in enumerate(struct_features):
        y_pos = 5.9 - i * 0.45
        ax.text(7.0, y_pos, feat, fontsize=10, ha='left', va='center')
        ax.text(8.9, y_pos, r'$\longrightarrow$', fontsize=12, ha='center', va='center', color=orange)
        if i == 0:
            ax.text(10.8, y_pos, r'$s(v_i) \in \mathbb{R}^5$', fontsize=10, ha='left', va='center',
                    fontweight='bold', color=orange)

    ax.annotate('', xy=(3.1, 2.8), xytext=(3.1, 3.5),
                arrowprops=dict(arrowstyle='->', color=green, lw=2))
    ax.annotate('', xy=(8.9, 2.8), xytext=(8.9, 3.5),
                arrowprops=dict(arrowstyle='->', color=orange, lw=2))

    # Layer 3: Fusion
    rect_fusion = plt.Rectangle((2.0, 1.5), 8.0, 1.2, facecolor='#e8daef', edgecolor='#8e44ad', linewidth=1.5, alpha=0.7)
    ax.add_patch(rect_fusion)
    ax.text(6, 2.3, r'Concat Fusion:  $h_i = \mathrm{Concat}(z_i, s(v_i)) \in \mathbb{R}^{69}$',
            fontsize=12, ha='center', va='center', fontweight='bold', color='#8e44ad')

    ax.annotate('', xy=(6, 0.8), xytext=(6, 1.5),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # Layer 4: KNN Scoring
    rect_knn = plt.Rectangle((1.5, 0.0), 9.0, 0.7, facecolor='#fdebd0', edgecolor=gray, linewidth=1.5, alpha=0.7)
    ax.add_patch(rect_knn)
    ax.text(6, 0.35, r'KNN Anomaly Scoring:  $\mathrm{score}(v_i) = \frac{1}{K}\sum_{j=1}^{K}\mathrm{dist}(h_i, h_{\mathrm{train}}^{(j)})$',
            fontsize=11, ha='center', va='center')

    plt.tight_layout()
    plt.savefig('paper/figures/architecture.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('paper/figures/architecture.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved architecture diagram")


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    set_random_seed(0)

    datasets = ['cadets', 'trace', 'theia']
    datasets_data = {}

    for ds in datasets:
        print(f"Collecting data for {ds}...")
        datasets_data[ds] = collect_data(ds, device)

    print("Generating figures...")
    generate_architecture_diagram()  # no data dependency, fast
    generate_roc_curves(datasets_data)
    generate_pr_curves(datasets_data)
    generate_feature_boxplots(datasets_data)
    print("All figures generated!")


if __name__ == '__main__':
    main()
