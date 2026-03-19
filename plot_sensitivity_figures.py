"""
Parameter Sensitivity Analysis Figures for Paper
Generates 3 line plots showing Precision, Recall, F1-score, FPR across:
  - epochs
  - hidden_dim (num_hiddens)
  - num_layers
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
INPUT_CSV = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\sensitivity_results\all_sensitivity_data.csv'
OUTPUT_DIR = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\sensitivity_results'

# Paper-style matplotlib settings
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'axes.linewidth': 1.0,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.4,
    'lines.linewidth': 0.5,
    'lines.markersize': 5,
})

# Metric display config: column_name -> (label, linestyle, marker, color)
METRICS = {
    'precision': ('Precision',  '-',  'o', '#2196F3'),   # blue  solid  circle
    'recall':    ('Recall',     '--', 's', '#F44336'),   # red   dashed square
    'f1_score':  ('F1-Score',   '-.',  '^', '#4CAF50'),   # green dash-dot triangle
    'FPR':       ('FPR',        ':',  'D', '#FF9800'),   # orange dotted diamond
}

DATASET_COLORS = {
    'streamspot': '#1976D2',
    'wget':       '#E64A19',
    'trace':      '#388E3C',
}
DATASET_LABELS = {
    'streamspot': 'StreamSpot',
    'wget':       'Wget',
    'trace':      'DARPA E3 Trace',
}

# ──────────────────────────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV)
df.columns = df.columns.str.strip()

print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")
print(f"Datasets: {df['Dataset'].unique()}")


def get_baseline(dataset):
    """Return the baseline (fixed) params for a given dataset."""
    if dataset == 'streamspot':
        return {'epochs': 5, 'hidden_dim': 256, 'num_layers': 4}
    elif dataset == 'wget':
        return {'epochs': 2, 'hidden_dim': 256, 'num_layers': 4}
    elif dataset == 'trace':
        return {'epochs': 50, 'hidden_dim': 64, 'num_layers': 3}
    return {}


def filter_sweep(df, dataset, sweep_param, fixed_params):
    """Get rows where only sweep_param varies; all other params are fixed."""
    sub = df[df['Dataset'] == dataset].copy()
    for col, val in fixed_params.items():
        if col != sweep_param:
            sub = sub[sub[col] == val]
    return sub.sort_values(sweep_param)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: draw one subplot panel
# ──────────────────────────────────────────────────────────────────────────────
def draw_panel(ax, rows, sweep_param, dataset, param_label):
    xs = rows[sweep_param].values
    if len(xs) == 0:
        ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center')
        return

    for col, (label, ls, marker, color) in METRICS.items():
        ys = rows[col].values
        ax.plot(xs, ys, linestyle=ls, marker=marker, color=color,
                label=label, linewidth=2.0, markersize=7)

    ax.set_xlabel(param_label, fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.arange(0.0, 1.1, 0.2))
    ax.set_xticks(xs)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_title(DATASET_LABELS.get(dataset, dataset), fontweight='bold')


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 – Epoch sensitivity
# ──────────────────────────────────────────────────────────────────────────────
def make_figure_epochs():
    sweep = 'epochs'
    param_label = 'Number of Epochs'

    # Collect all datasets that have epoch variation
    datasets_with_sweep = []
    for ds in ['streamspot', 'wget', 'trace']:
        baseline = get_baseline(ds)
        rows = filter_sweep(df, ds, sweep, baseline)
        if len(rows) > 1:
            datasets_with_sweep.append((ds, rows))

    if not datasets_with_sweep:
        print("No epoch sweep data available – skipping figure.")
        return

    n = len(datasets_with_sweep)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (ds, rows) in zip(axes, datasets_with_sweep):
        draw_panel(ax, rows, sweep, ds, param_label)

    # Shared legend below the figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(METRICS),
               frameon=True, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Sensitivity to Number of Epochs', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ('pdf', 'png'):
        path = os.path.join(OUTPUT_DIR, f'sensitivity_epochs.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  Saved: {path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 – Hidden dimension sensitivity
# ──────────────────────────────────────────────────────────────────────────────
def make_figure_hidden():
    sweep = 'hidden_dim'
    param_label = 'Hidden Dimension'

    datasets_with_sweep = []
    for ds in ['streamspot', 'wget', 'trace']:
        baseline = get_baseline(ds)
        rows = filter_sweep(df, ds, sweep, baseline)
        if len(rows) > 1:
            datasets_with_sweep.append((ds, rows))

    if not datasets_with_sweep:
        print("No hidden_dim sweep data available – skipping figure.")
        return

    n = len(datasets_with_sweep)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (ds, rows) in zip(axes, datasets_with_sweep):
        draw_panel(ax, rows, sweep, ds, param_label)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(METRICS),
               frameon=True, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Sensitivity to Hidden Dimension', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ('pdf', 'png'):
        path = os.path.join(OUTPUT_DIR, f'sensitivity_hidden_dim.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  Saved: {path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 – Number of layers sensitivity
# ──────────────────────────────────────────────────────────────────────────────
def make_figure_layers():
    sweep = 'num_layers'
    param_label = 'Number of Layers'

    datasets_with_sweep = []
    for ds in ['streamspot', 'wget', 'trace']:
        baseline = get_baseline(ds)
        rows = filter_sweep(df, ds, sweep, baseline)
        if len(rows) > 1:
            datasets_with_sweep.append((ds, rows))

    if not datasets_with_sweep:
        print("No num_layers sweep data available – skipping figure.")
        return

    n = len(datasets_with_sweep)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (ds, rows) in zip(axes, datasets_with_sweep):
        draw_panel(ax, rows, sweep, ds, param_label)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(METRICS),
               frameon=True, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Sensitivity to Number of Layers', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    for ext in ('pdf', 'png'):
        path = os.path.join(OUTPUT_DIR, f'sensitivity_layers.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  Saved: {path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────
print("\n--- Figure 1: Epoch sensitivity ---")
make_figure_epochs()

print("\n--- Figure 2: Hidden dimension sensitivity ---")
make_figure_hidden()

print("\n--- Figure 3: Layers sensitivity ---")
make_figure_layers()

print("\nAll figures saved to:", OUTPUT_DIR)
