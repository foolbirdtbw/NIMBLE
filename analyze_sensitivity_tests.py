"""
Comprehensive Parameter Sensitivity and Resource Overhead Analysis
for NIMBLE Sensitivity Tests

Generates publication-ready tables and figures
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

# Configuration
base_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE'
data_file = os.path.join(base_dir, 'sensitivity_test', 'full_summary_20260107_135907.csv')
output_dir = os.path.join(base_dir, 'sensitivity_results')
os.makedirs(output_dir, exist_ok=True)

# Set publication-quality plotting parameters
plt.rcParams.update({
    'figure.dpi': 300,
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'lines.linewidth': 2,
    'lines.markersize': 8
})

# Load data
print("="*80)
print("LOADING DATA")
print("="*80)
df = pd.read_csv(data_file)

print(f"Loaded {len(df)} experimental results")
print(f"Columns: {df.columns.tolist()}")
print(f"\nDatasets: {df['Dataset'].unique()}")

# Parse parameters from method names
def extract_parameters(method_name):
    """Extract epochs, hidden_dim, and num_layers from method name"""
    params = {
        'epochs': None,
        'hidden_dim': None,
        'num_layers': None,
        'method_base': 'graphsage_denoising'
    }
    
    # Extract epochs
    epoch_match = re.search(r'epochs?(\d+)', method_name)
    if epoch_match:
        params['epochs'] = int(epoch_match.group(1))
    
    # Extract hidden dimensions
    hiddendim_match = re.search(r'hiddendim[_]?(\d+)', method_name)
    if hiddendim_match:
        params['hidden_dim'] = int(hiddendim_match.group(1))
    
    # Extract number of layers
    layers_match = re.search(r'numlayers[_]?(\d+)', method_name)
    if layers_match:
        params['num_layers'] = int(layers_match.group(1))
    
    return params

# Add parameter columns
param_data = df['Method'].apply(extract_parameters).apply(pd.Series)
df = pd.concat([df, param_data], axis=1)

# Clean column names (handle potential spaces or encoding issues)
df.columns = df.columns.str.strip()

# Rename columns for easier access
df = df.rename(columns={
    'Training Time (s)': 'training_time',
    'Training Memory (MB)': 'memory_usage',
    'F1': 'f1_score',
    'AUC': 'auc',
    'Precision': 'precision',
    'Recall': 'recall',
    'Accuracy': 'accuracy'
})

# Ensure these columns exist
if 'training_time' not in df.columns:
    print("Warning: training_time column not found, creating dummy column")
    df['training_time'] = 0
if 'memory_usage' not in df.columns:
    print("Warning: memory_usage column not found, creating dummy column")
    df['memory_usage'] = 0

print("\nData with parameters:")
print(df[['Dataset', 'Method', 'epochs', 'hidden_dim', 'num_layers', 'auc', 'f1_score']].head(10))

# Save enriched data
df.to_csv(os.path.join(output_dir, 'sensitivity_data_with_parameters.csv'), index=False)

print("\n" + "="*80)
print("PART 1: EPOCH SENSITIVITY ANALYSIS")
print("="*80)

# Filter experiments with fixed hidden_dim and num_layers, varying epochs
# Focus on hidden_dim=256, num_layers=4 for consistency
epoch_study = df[(df['hidden_dim'] == 256) & (df['num_layers'] == 4) & (df['epochs'].notna())].copy()
epoch_study = epoch_study.sort_values(['Dataset', 'epochs'])

print(f"\nEpoch sensitivity experiments: {len(epoch_study)}")
print("\nEpoch Sensitivity Data:")
print(epoch_study[['Dataset', 'epochs', 'auc', 'f1_score', 'precision', 'recall']].to_string(index=False))

if len(epoch_study) > 0:
    # Create epoch sensitivity table
    epoch_table = epoch_study.groupby(['epochs', 'Dataset']).agg({
        'auc': 'mean',
        'f1_score': 'mean',
        'precision': 'mean',
        'recall': 'mean',
        'training_time': 'mean',
        'memory_usage': 'mean'
    }).reset_index()
    
    print("\nEpoch Sensitivity Table:")
    print(epoch_table.to_string(index=False))
    
    epoch_table.to_csv(os.path.join(output_dir, 'table1_epoch_sensitivity.csv'), index=False)
    epoch_table.to_latex(os.path.join(output_dir, 'table1_epoch_sensitivity.tex'), 
                        index=False, float_format="%.4f",
                        caption="Parameter Sensitivity: Impact of Training Epochs (Hidden Dim=256, Layers=4)",
                        label="tab:epoch_sensitivity")
    print("✓ Saved Table 1: Epoch Sensitivity")

print("\n" + "="*80)
print("PART 2: HIDDEN DIMENSION SENSITIVITY ANALYSIS")
print("="*80)

# Filter experiments with fixed epochs and num_layers, varying hidden_dim
# Focus on epochs=50, num_layers=3 for consistency
hiddendim_study = df[(df['epochs'] == 50) & (df['num_layers'] == 3) & (df['hidden_dim'].notna())].copy()
hiddendim_study = hiddendim_study.sort_values(['Dataset', 'hidden_dim'])

print(f"\nHidden dimension sensitivity experiments: {len(hiddendim_study)}")
print("\nHidden Dimension Sensitivity Data:")
print(hiddendim_study[['Dataset', 'hidden_dim', 'auc', 'f1_score', 'training_time', 'memory_usage']].to_string(index=False))

if len(hiddendim_study) > 0:
    # Create hidden dim sensitivity table
    hiddendim_table = hiddendim_study.groupby(['hidden_dim', 'Dataset']).agg({
        'auc': 'mean',
        'f1_score': 'mean',
        'precision': 'mean',
        'recall': 'mean',
        'training_time': 'mean',
        'memory_usage': 'mean'
    }).reset_index()
    
    print("\nHidden Dimension Sensitivity Table:")
    print(hiddendim_table.to_string(index=False))
    
    hiddendim_table.to_csv(os.path.join(output_dir, 'table2_hidden_dim_sensitivity.csv'), index=False)
    hiddendim_table.to_latex(os.path.join(output_dir, 'table2_hidden_dim_sensitivity.tex'), 
                            index=False, float_format="%.4f",
                            caption="Parameter Sensitivity: Impact of Hidden Dimensions (Epochs=50, Layers=3)",
                            label="tab:hiddendim_sensitivity")
    print("✓ Saved Table 2: Hidden Dimension Sensitivity")

print("\n" + "="*80)
print("PART 3: LAYER COUNT SENSITIVITY ANALYSIS")
print("="*80)

# Filter experiments with fixed epochs and hidden_dim, varying num_layers
# Focus on epochs=50, hidden_dim=64 for consistency
layer_study = df[(df['epochs'] == 50) & (df['hidden_dim'] == 64) & (df['num_layers'].notna())].copy()
layer_study = layer_study.sort_values(['Dataset', 'num_layers'])

print(f"\nLayer count sensitivity experiments: {len(layer_study)}")
print("\nLayer Count Sensitivity Data:")
print(layer_study[['Dataset', 'num_layers', 'auc', 'f1_score', 'training_time', 'memory_usage']].to_string(index=False))

if len(layer_study) > 0:
    # Create layer sensitivity table
    layer_table = layer_study.groupby(['num_layers', 'Dataset']).agg({
        'auc': 'mean',
        'f1_score': 'mean',
        'precision': 'mean',
        'recall': 'mean',
        'training_time': 'mean',
        'memory_usage': 'mean'
    }).reset_index()
    
    print("\nLayer Count Sensitivity Table:")
    print(layer_table.to_string(index=False))
    
    layer_table.to_csv(os.path.join(output_dir, 'table3_layer_sensitivity.csv'), index=False)
    layer_table.to_latex(os.path.join(output_dir, 'table3_layer_sensitivity.tex'), 
                        index=False, float_format="%.4f",
                        caption="Parameter Sensitivity: Impact of Layer Count (Epochs=50, Hidden Dim=64)",
                        label="tab:layer_sensitivity")
    print("✓ Saved Table 3: Layer Count Sensitivity")

print("\n" + "="*80)
print("PART 4: COMPREHENSIVE PARAMETER TABLE")
print("="*80)

# Create comprehensive table with all parameter combinations
comprehensive_table = df.groupby(['epochs', 'hidden_dim', 'num_layers', 'Dataset']).agg({
    'auc': 'mean',
    'f1_score': 'mean',
    'training_time': 'mean',
    'memory_usage': 'mean'
}).reset_index()

comprehensive_table = comprehensive_table.sort_values(['Dataset', 'epochs', 'hidden_dim', 'num_layers'])

print("\nComprehensive Parameter Table:")
print(comprehensive_table.to_string(index=False))

comprehensive_table.to_csv(os.path.join(output_dir, 'table4_comprehensive_parameters.csv'), index=False)
comprehensive_table.to_latex(os.path.join(output_dir, 'table4_comprehensive_parameters.tex'), 
                             index=False, float_format="%.4f",
                             caption="Comprehensive Parameter Sensitivity Analysis",
                             label="tab:comprehensive_params")
print("✓ Saved Table 4: Comprehensive Parameters")

print("\n" + "="*80)
print("PART 5: RESOURCE OVERHEAD SUMMARY")
print("="*80)

# Create resource overhead summary
resource_summary = df.groupby('Dataset').agg({
    'training_time': ['min', 'max', 'mean', 'std'],
    'memory_usage': ['min', 'max', 'mean', 'std'],
    'auc': ['min', 'max', 'mean', 'std'],
    'f1_score': ['min', 'max', 'mean', 'std']
}).reset_index()

print("\nResource Overhead Summary:")
print(resource_summary.to_string())

resource_summary.to_csv(os.path.join(output_dir, 'table5_resource_summary.csv'))
print("✓ Saved Table 5: Resource Overhead Summary")

print("\n" + "="*80)
print("CREATING FIGURES")
print("="*80)

# Figure 1: Epoch Sensitivity (if data available)
if len(epoch_study) > 0:
    try:
        datasets = epoch_study['Dataset'].unique()
        n_datasets = len(datasets)
        
        if n_datasets > 0:
            fig, axes = plt.subplots(1, n_datasets, figsize=(max(14, n_datasets*5), 4))
            if n_datasets == 1:
                axes = [axes]
            
            for idx, dataset in enumerate(datasets):
                data = epoch_study[epoch_study['Dataset'] == dataset].sort_values('epochs')
                
                if len(data) > 0:
                    ax = axes[idx]
                    ax2 = ax.twinx()
                    
                    # Plot performance metrics on left axis
                    l1 = ax.plot(data['epochs'], data['auc'], 'o-', label='AUC', color='#2E86AB', linewidth=2.5)
                    l2 = ax.plot(data['epochs'], data['f1_score'], 's-', label='F1-Score', color='#A23B72', linewidth=2.5)
                    
                    # Plot resource metrics on right axis
                    l3 = ax2.plot(data['epochs'], data['training_time'], '^--', label='Time (s)', 
                                 color='#F18F01', linewidth=2, alpha=0.7)
                    
                    ax.set_xlabel('Training Epochs', fontweight='bold')
                    ax.set_ylabel('Performance Score', fontweight='bold')
                    ax2.set_ylabel('Training Time (s)', color='#F18F01', fontweight='bold')
                    ax2.tick_params(axis='y', labelcolor='#F18F01')
                    ax.set_title(f'{dataset.capitalize()} Dataset', fontweight='bold')
                    ax.grid(True, alpha=0.3, linestyle='--')
                    ax.set_ylim([0, 1.05])
                    
                    # Combined legend
                    lns = l1 + l2 + l3
                    labs = [l.get_label() for l in lns]
                    ax.legend(lns, labs, loc='best', framealpha=0.9)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'figure1_epoch_sensitivity.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(output_dir, 'figure1_epoch_sensitivity.pdf'), bbox_inches='tight')
            print("✓ Created Figure 1: Epoch Sensitivity")
            plt.close()
    except Exception as e:
        print(f"Warning: Could not create Figure 1: {e}")
        plt.close('all')

# Figure 2: Hidden Dimension Sensitivity (if data available)
if len(hiddendim_study) > 0:
    datasets = hiddendim_study['Dataset'].unique()
    fig, axes = plt.subplots(1, max(len(datasets), 1), figsize=(14, 4))
    if len(datasets) == 1:
        axes = [axes]
    elif len(datasets) == 0:
        axes = []
    
    for idx, dataset in enumerate(datasets):
        data = hiddendim_study[hiddendim_study['Dataset'] == dataset].sort_values('hidden_dim')
        ax = axes[idx]
        ax2 = ax.twinx()
        
        l1 = ax.plot(data['hidden_dim'], data['auc'], 'o-', label='AUC', color='#2E86AB', linewidth=2.5)
        l2 = ax.plot(data['hidden_dim'], data['f1_score'], 's-', label='F1-Score', color='#A23B72', linewidth=2.5)
        l3 = ax2.plot(data['hidden_dim'], data['memory_usage'], '^--', label='Memory (MB)', 
                     color='#C73E1D', linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Hidden Dimensions', fontweight='bold')
        ax.set_ylabel('Performance Score', fontweight='bold')
        ax2.set_ylabel('Memory Usage (MB)', color='#C73E1D', fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='#C73E1D')
        ax.set_title(f'{dataset.capitalize()} Dataset', fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([0, 1.05])
        
        lns = l1 + l2 + l3
        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc='best', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure2_hidden_dim_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure2_hidden_dim_sensitivity.pdf'), bbox_inches='tight')
    print("✓ Created Figure 2: Hidden Dimension Sensitivity")
    plt.close()

# Figure 3: Layer Count Sensitivity (if data available)
if len(layer_study) > 0:
    datasets = layer_study['Dataset'].unique()
    fig, axes = plt.subplots(1, max(len(datasets), 1), figsize=(14, 4))
    if len(datasets) == 1:
        axes = [axes]
    elif len(datasets) == 0:
        axes = []
    
    for idx, dataset in enumerate(datasets):
        data = layer_study[layer_study['Dataset'] == dataset].sort_values('num_layers')
        ax = axes[idx]
        
        width = 0.35
        x = np.arange(len(data))
        
        ax.bar(x - width/2, data['auc'], width, label='AUC', color='#2E86AB', alpha=0.8)
        ax.bar(x + width/2, data['f1_score'], width, label='F1-Score', color='#A23B72', alpha=0.8)
        
        ax.set_xlabel('Number of Layers', fontweight='bold')
        ax.set_ylabel('Performance Score', fontweight='bold')
        ax.set_title(f'{dataset.capitalize()} Dataset', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(data['num_layers'].astype(int))
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure3_layer_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure3_layer_sensitivity.pdf'), bbox_inches='tight')
    print("✓ Created Figure 3: Layer Count Sensitivity")
    plt.close()

# Figure 4: Resource Overhead Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training time vs performance
ax1 = axes[0]
datasets = df['Dataset'].unique()
colors = ['#2E86AB', '#A23B72', '#F18F01']

for idx, dataset in enumerate(datasets):
    data = df[df['Dataset'] == dataset]
    scatter = ax1.scatter(data['training_time'], data['auc'], 
                         s=data['memory_usage']/20, alpha=0.6, 
                         c=[colors[idx % len(colors)]], label=dataset.capitalize())

ax1.set_xlabel('Training Time (s)', fontweight='bold')
ax1.set_ylabel('AUC', fontweight='bold')
ax1.set_title('Performance vs. Training Time', fontweight='bold')
ax1.legend(title='Dataset', loc='best', framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.text(0.02, 0.98, 'Bubble size ∝ Memory Usage', transform=ax1.transAxes, 
        fontsize=8, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Memory usage vs performance
ax2 = axes[1]
for idx, dataset in enumerate(datasets):
    data = df[df['Dataset'] == dataset]
    scatter = ax2.scatter(data['memory_usage'], data['f1_score'], 
                         s=data['training_time']*2, alpha=0.6,
                         c=[colors[idx % len(colors)]], label=dataset.capitalize())

ax2.set_xlabel('Memory Usage (MB)', fontweight='bold')
ax2.set_ylabel('F1-Score', fontweight='bold')
ax2.set_title('Performance vs. Memory Usage', fontweight='bold')
ax2.legend(title='Dataset', loc='best', framealpha=0.9)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.text(0.02, 0.98, 'Bubble size ∝ Training Time', transform=ax2.transAxes, 
        fontsize=8, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure4_resource_overhead.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'figure4_resource_overhead.pdf'), bbox_inches='tight')
print("✓ Created Figure 4: Resource Overhead Analysis")
plt.close()

# Figure 5: Performance Heatmap by Parameters
# Create heatmap for each dataset showing AUC across parameter combinations
for dataset in df['Dataset'].unique():
    dataset_data = df[df['Dataset'] == dataset].copy()
    
    # Pivot table for heatmap: epochs vs hidden_dim
    pivot_data = dataset_data.pivot_table(
        values='auc', 
        index='epochs', 
        columns='hidden_dim', 
        aggfunc='mean'
    )
    
    if not pivot_data.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(pivot_data.values, cmap='RdYlGn', aspect='auto', vmin=0.5, vmax=1.0)
        
        ax.set_xticks(np.arange(len(pivot_data.columns)))
        ax.set_yticks(np.arange(len(pivot_data.index)))
        ax.set_xticklabels(pivot_data.columns)
        ax.set_yticklabels(pivot_data.index)
        
        ax.set_xlabel('Hidden Dimensions', fontweight='bold')
        ax.set_ylabel('Training Epochs', fontweight='bold')
        ax.set_title(f'AUC Heatmap: {dataset.capitalize()} Dataset', fontweight='bold', pad=20)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('AUC', rotation=270, labelpad=20, fontweight='bold')
        
        # Add text annotations
        for i in range(len(pivot_data.index)):
            for j in range(len(pivot_data.columns)):
                if not np.isnan(pivot_data.values[i, j]):
                    text = ax.text(j, i, f'{pivot_data.values[i, j]:.3f}',
                                 ha="center", va="center", color="black", fontsize=8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'figure5_heatmap_{dataset}.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_dir, f'figure5_heatmap_{dataset}.pdf'), bbox_inches='tight')
        print(f"✓ Created Figure 5: AUC Heatmap for {dataset.capitalize()}")
        plt.close()

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nAll results saved to: {output_dir}")
print("\nGenerated Files:")
print("\nTables (CSV):")
print("  - table1_epoch_sensitivity.csv")
print("  - table2_hidden_dim_sensitivity.csv")
print("  - table3_layer_sensitivity.csv")
print("  - table4_comprehensive_parameters.csv")
print("  - table5_resource_summary.csv")
print("\nTables (LaTeX):")
print("  - table1_epoch_sensitivity.tex")
print("  - table2_hidden_dim_sensitivity.tex")
print("  - table3_layer_sensitivity.tex")
print("  - table4_comprehensive_parameters.tex")
print("\nFigures (PNG & PDF):")
print("  - figure1_epoch_sensitivity.{png,pdf}")
print("  - figure2_hidden_dim_sensitivity.{png,pdf}")
print("  - figure3_layer_sensitivity.{png,pdf}")
print("  - figure4_resource_overhead.{png,pdf}")
print("  - figure5_heatmap_[dataset].{png,pdf}")
