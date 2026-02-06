"""
Parameter Sensitivity and Resource Overhead Analysis for NIMBLE Experiments
Creates publication-ready tables and figures
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path

# Configuration
base_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE'
data_file = os.path.join(base_dir, 'experiment_results', 'all_experiments_with_metrics.csv')
output_dir = os.path.join(base_dir, 'experiment_results')
os.makedirs(output_dir, exist_ok=True)

# Load data
df = pd.read_csv(data_file)

print("="*80)
print("LOADED DATA SUMMARY")
print("="*80)
print(f"Total experiments: {len(df)}")
print(f"Experiments: {sorted(df['experiment'].unique())}")
print(f"Datasets: {sorted(df['dataset'].unique())}")
print()

# ============================================================================
# PART 1: PARAMETER SENSITIVITY ANALYSIS
# ============================================================================

print("="*80)
print("PART 1: PARAMETER SENSITIVITY ANALYSIS")
print("="*80)

# Extract parameter variations from experiment names
def parse_parameters(exp_name):
    """Extract parameters from experiment name"""
    params = {
        'model': exp_name,
        'epochs': None,
        'hidden_dim': None,
        'num_layers': None,
        'denoising': 'denosing' in exp_name or 'denoising' in exp_name
    }
    
    # Extract epochs
    epoch_match = re.search(r'epoch(\d+)', exp_name)
    if epoch_match:
        params['epochs'] = int(epoch_match.group(1))
    
    # Extract hidden dimensions
    hiddendim_match = re.search(r'hiddendim[_]?(\d+)', exp_name)
    if hiddendim_match:
        params['hidden_dim'] = int(hiddendim_match.group(1))
    
    # Extract number of layers
    layers_match = re.search(r'numlayers[_]?(\d+)', exp_name)
    if layers_match:
        params['num_layers'] = int(layers_match.group(1))
    
    return params

# Add parameter columns
param_data = df['experiment'].apply(parse_parameters).apply(pd.Series)
df_with_params = pd.concat([df, param_data], axis=1)

# Save enriched data
df_with_params.to_csv(os.path.join(output_dir, 'experiments_with_parameters.csv'), index=False)

# Filter for parameter sensitivity experiments (GraphSAGE with denoising variants)
param_exp = df_with_params[df_with_params['denoising'] == True].copy()

print(f"\nParameter sensitivity experiments: {len(param_exp)}")
print(f"Experiments included: {sorted(param_exp['experiment'].unique())}")

# ============================================================================
# TABLE 1: Parameter Sensitivity Study
# ============================================================================

print("\n" + "="*80)
print("Creating Table 1: Parameter Sensitivity Analysis")
print("="*80)

# Group by experiment and dataset
param_summary = param_exp.groupby(['experiment', 'dataset']).agg({
    'epochs': 'first',
    'hidden_dim': 'first',
    'num_layers': 'first',
    'auc': 'mean',
    'f1_score': 'mean',
    'accuracy': 'mean',
    'training_time': 'mean',
    'training_memory_usage': 'mean'
}).reset_index()

# Create a cleaner table for epoch sensitivity
epoch_sensitivity = param_exp[param_exp['epochs'].notna()].groupby(['epochs', 'dataset']).agg({
    'auc': 'mean',
    'f1_score': 'mean',
    'precision': 'mean',
    'recall': 'mean',
    'training_time': 'mean',
    'training_memory_usage': 'mean'
}).reset_index()

epoch_sensitivity = epoch_sensitivity.sort_values(['dataset', 'epochs'])

print("\nEpoch Sensitivity Table:")
print(epoch_sensitivity.to_string(index=False))

# Save table
epoch_sensitivity.to_csv(os.path.join(output_dir, 'table1_epoch_sensitivity.csv'), index=False)
epoch_sensitivity.to_latex(os.path.join(output_dir, 'table1_epoch_sensitivity.tex'), index=False, 
                           float_format="%.4f", caption="Parameter Sensitivity: Impact of Training Epochs",
                           label="tab:epoch_sensitivity")

# Create table for hidden dimension and layer sensitivity
dim_layer_exp = param_exp[param_exp['hidden_dim'].notna() | param_exp['num_layers'].notna()]
if len(dim_layer_exp) > 0:
    dim_layer_summary = dim_layer_exp.groupby(['hidden_dim', 'num_layers', 'dataset']).agg({
        'auc': 'mean',
        'f1_score': 'mean',
        'training_time': 'mean',
        'training_memory_usage': 'mean'
    }).reset_index()
    
    print("\n\nHidden Dimension & Layer Sensitivity Table:")
    print(dim_layer_summary.to_string(index=False))
    
    dim_layer_summary.to_csv(os.path.join(output_dir, 'table2_dimension_layer_sensitivity.csv'), index=False)
    dim_layer_summary.to_latex(os.path.join(output_dir, 'table2_dimension_layer_sensitivity.tex'), 
                               index=False, float_format="%.4f",
                               caption="Parameter Sensitivity: Impact of Hidden Dimensions and Layers",
                               label="tab:dim_layer_sensitivity")

# ============================================================================
# TABLE 2: Model Comparison (Resource Overhead)
# ============================================================================

print("\n" + "="*80)
print("Creating Table 2: Model Comparison - Resource Overhead")
print("="*80)

# Select main model variants for comparison
main_models = ['baseline', 'graphsage', 'graphsage_denoising', 'GCNII', 'gin', 'transformer', 'new_baseline']
model_comparison = df_with_params[df_with_params['experiment'].isin(main_models)].copy()

# Create comprehensive comparison table
model_summary = model_comparison.groupby(['experiment', 'dataset']).agg({
    'auc': 'mean',
    'f1_score': 'mean',
    'precision': 'mean',
    'recall': 'mean',
    'accuracy': 'mean',
    'training_time': 'mean',
    'training_memory_usage': 'mean'
}).reset_index()

# Pivot for better readability
model_summary_pivot = model_summary.pivot(index='experiment', columns='dataset', 
                                         values=['auc', 'training_time', 'training_memory_usage'])

print("\nModel Comparison Table:")
print(model_summary.to_string(index=False))

# Save tables
model_summary.to_csv(os.path.join(output_dir, 'table3_model_comparison.csv'), index=False)
model_summary.to_latex(os.path.join(output_dir, 'table3_model_comparison.tex'), index=False,
                      float_format="%.4f", caption="Model Comparison: Performance and Resource Overhead",
                      label="tab:model_comparison")

# ============================================================================
# PART 2: FIGURES
# ============================================================================

print("\n" + "="*80)
print("Creating Figures")
print("="*80)

# Set up matplotlib for publication quality
plt.rcParams.update({
    'figure.dpi': 300,
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 10,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12
})

# Figure 1: Epoch Sensitivity
if len(epoch_sensitivity) > 0:
    datasets = epoch_sensitivity['dataset'].unique()
    n_datasets = len(datasets)
    
    fig, axes = plt.subplots(1, n_datasets, figsize=(12, 4))
    if n_datasets == 1:
        axes = [axes]
    
    for idx, dataset in enumerate(datasets):
        data = epoch_sensitivity[epoch_sensitivity['dataset'] == dataset]
        ax = axes[idx]
        
        ax2 = ax.twinx()
        
        # Plot AUC and F1-score on left axis
        l1 = ax.plot(data['epochs'], data['auc'], 'o-', label='AUC', linewidth=2, markersize=6)
        l2 = ax.plot(data['epochs'], data['f1_score'], 's-', label='F1-Score', linewidth=2, markersize=6)
        
        # Plot training time on right axis
        l3 = ax2.plot(data['epochs'], data['training_time'], '^--', color='red', 
                     label='Training Time', linewidth=2, markersize=6, alpha=0.7)
        
        ax.set_xlabel('Training Epochs')
        ax.set_ylabel('Performance Score')
        ax2.set_ylabel('Training Time (s)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        ax.set_title(f'{dataset.capitalize()} Dataset')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        # Combine legends
        lns = l1 + l2 + l3
        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure1_epoch_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure1_epoch_sensitivity.pdf'), bbox_inches='tight')
    print("✓ Created Figure 1: Epoch Sensitivity")
    plt.close()

# Figure 2: Model Performance Comparison
if len(model_summary) > 0:
    datasets = model_summary['dataset'].unique()
    metrics = ['auc', 'f1_score', 'precision', 'recall']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Prepare data for grouped bar chart
        pivot_data = model_summary.pivot(index='experiment', columns='dataset', values=metric)
        pivot_data.plot(kind='bar', ax=ax, width=0.8)
        
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_xlabel('Model')
        ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
        ax.legend(title='Dataset', loc='best')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.05])
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure2_model_performance.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure2_model_performance.pdf'), bbox_inches='tight')
    print("✓ Created Figure 2: Model Performance Comparison")
    plt.close()

# Figure 3: Resource Overhead
if len(model_summary) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training time comparison
    ax1 = axes[0]
    pivot_time = model_summary.pivot(index='experiment', columns='dataset', values='training_time')
    pivot_time.plot(kind='bar', ax=ax1, width=0.8)
    ax1.set_ylabel('Training Time (seconds)')
    ax1.set_xlabel('Model')
    ax1.set_title('Training Time Comparison')
    ax1.legend(title='Dataset', loc='best')
    ax1.grid(True, alpha=0.3, axis='y')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Memory usage comparison
    ax2 = axes[1]
    pivot_memory = model_summary.pivot(index='experiment', columns='dataset', values='training_memory_usage')
    pivot_memory.plot(kind='bar', ax=ax2, width=0.8)
    ax2.set_ylabel('Memory Usage (MB)')
    ax2.set_xlabel('Model')
    ax2.set_title('Memory Usage Comparison')
    ax2.legend(title='Dataset', loc='best')
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure3_resource_overhead.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure3_resource_overhead.pdf'), bbox_inches='tight')
    print("✓ Created Figure 3: Resource Overhead Comparison")
    plt.close()

# Figure 4: Performance vs Resource Trade-off
if len(model_summary) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, dataset in enumerate(model_summary['dataset'].unique()[:2]):
        ax = axes[idx] if len(model_summary['dataset'].unique()) > 1 else axes
        data = model_summary[model_summary['dataset'] == dataset]
        
        # Scatter plot: AUC vs Training Time
        scatter = ax.scatter(data['training_time'], data['auc'], 
                           s=data['training_memory_usage']/10, alpha=0.6, c=range(len(data)))
        
        # Annotate points
        for i, row in data.iterrows():
            ax.annotate(row['experiment'], (row['training_time'], row['auc']), 
                       fontsize=8, alpha=0.8, xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel('Training Time (seconds)')
        ax.set_ylabel('AUC')
        ax.set_title(f'Performance vs. Efficiency Trade-off ({dataset.capitalize()})')
        ax.grid(True, alpha=0.3)
        
        # Add legend for bubble size
        ax.text(0.02, 0.98, 'Bubble size ∝ Memory Usage', 
               transform=ax.transAxes, fontsize=8, va='top')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure4_performance_efficiency_tradeoff.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure4_performance_efficiency_tradeoff.pdf'), 
               bbox_inches='tight')
    print("✓ Created Figure 4: Performance vs. Efficiency Trade-off")
    plt.close()

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nAll tables and figures saved to: {output_dir}")
print("\nGenerated files:")
print("  Tables (CSV):")
print("    - table1_epoch_sensitivity.csv")
print("    - table2_dimension_layer_sensitivity.csv")
print("    - table3_model_comparison.csv")
print("  Tables (LaTeX):")
print("    - table1_epoch_sensitivity.tex")
print("    - table2_dimension_layer_sensitivity.tex")
print("    - table3_model_comparison.tex")
print("  Figures (PNG & PDF):")
print("    - figure1_epoch_sensitivity.{png,pdf}")
print("    - figure2_model_performance.{png,pdf}")
print("    - figure3_resource_overhead.{png,pdf}")
print("    - figure4_performance_efficiency_tradeoff.{png,pdf}")
