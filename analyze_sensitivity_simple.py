"""
Simplified Parameter Sensitivity Analysis for NIMBLE
Generates tables and basic figures
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# Configuration
base_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE'
data_file = os.path.join(base_dir, 'sensitivity_test', 'full_summary_20260107_135907.csv')
output_dir = os.path.join(base_dir, 'sensitivity_results')
os.makedirs(output_dir, exist_ok=True)

# Load and prepare data
print("Loading data...")
df = pd.read_csv(data_file)
df.columns = df.columns.str.strip()

# Rename columns
df = df.rename(columns={
    'Training Time (s)': 'training_time',
    'Training Memory (MB)': 'memory_usage',
    'F1': 'f1_score',
    'AUC': 'auc',
    'Precision': 'precision',
    'Recall': 'recall'
})

# Parse parameters
def extract_parameters(method_name):
    params = {'epochs': None, 'hidden_dim': None, 'num_layers': None}
    
    epoch_match = re.search(r'epochs?(\d+)', method_name)
    if epoch_match:
        params['epochs'] = int(epoch_match.group(1))
    
    hiddendim_match = re.search(r'hiddendim[_]?(\d+)', method_name)
    if hiddendim_match:
        params['hidden_dim'] = int(hiddendim_match.group(1))
    
    layers_match = re.search(r'numlayers[_]?(\d+)', method_name)
    if layers_match:
        params['num_layers'] = int(layers_match.group(1))
    
    return params

param_data = df['Method'].apply(extract_parameters).apply(pd.Series)
df = pd.concat([df, param_data], axis=1)

print(f"Loaded {len(df)} experiments")
print(f"Datasets: {df['Dataset'].unique()}")
print(f"Epoch range: {df['epochs'].min()}-{df['epochs'].max()}")
print(f"Hidden dim range: {df['hidden_dim'].min()}-{df['hidden_dim'].max()}")
print(f"Layer range: {df['num_layers'].min()}-{df['num_layers'].max()}")

# Save enriched data
df.to_csv(os.path.join(output_dir, 'all_sensitivity_data.csv'), index=False)

##############################################################################
# TABLES
##############################################################################

print("\n" + "="*80)
print("CREATING TABLES")
print("="*80)

# Table 1: Comprehensive parameter results
comprehensive = df[['Dataset', 'epochs', 'hidden_dim', 'num_layers', 'auc', 'f1_score', 
                     'precision', 'recall', 'training_time', 'memory_usage']].copy()
comprehensive = comprehensive.sort_values(['Dataset', 'epochs', 'hidden_dim', 'num_layers'])

comprehensive.to_csv(os.path.join(output_dir, 'table_all_results.csv'), index=False)
comprehensive.to_latex(os.path.join(output_dir, 'table_all_results.tex'), index=False, float_format="%.4f")
print("✓ Created: table_all_results.csv")

# Table 2: Best configurations per dataset
best_per_dataset = df.loc[df.groupby('Dataset')['auc'].idxmax()]
best_summary = best_per_dataset[['Dataset', 'epochs', 'hidden_dim', 'num_layers', 
                                  'auc', 'f1_score', 'training_time', 'memory_usage']]
best_summary.to_csv(os.path.join(output_dir, 'table_best_configs.csv'), index=False)
best_summary.to_latex(os.path.join(output_dir, 'table_best_configs.tex'), index=False, float_format="%.4f")
print("✓ Created: table_best_configs.csv")

# Table 3: Aggregated statistics by dataset
stats = df.groupby('Dataset').agg({
    'auc': ['mean', 'std', 'min', 'max'],
    'f1_score': ['mean', 'std', 'min', 'max'],
    'training_time': ['mean', 'std', 'min', 'max'],
    'memory_usage': ['mean', 'std', 'min', 'max']
}).round(4)
stats.to_csv(os.path.join(output_dir, 'table_statistics.csv'))
print("✓ Created: table_statistics.csv")

##############################################################################
# FIGURES
##############################################################################

print("\n" + "="*80)
print("CREATING FIGURES")
print("="*80)

plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

# Figure 1: Parameter impact on AUC
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Epochs vs AUC
for dataset in df['Dataset'].unique():
    data = df[df['Dataset'] == dataset].dropna(subset=['epochs', 'auc'])
    if len(data) > 0:
        axes[0].scatter(data['epochs'], data['auc'], label=dataset, alpha=0.6, s=50)
axes[0].set_xlabel('Training Epochs')
axes[0].set_ylabel('AUC')
axes[0].set_title('AUC vs. Training Epochs')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Hidden dim vs AUC
for dataset in df['Dataset'].unique():
    data = df[df['Dataset'] == dataset].dropna(subset=['hidden_dim', 'auc'])
    if len(data) > 0:
        axes[1].scatter(data['hidden_dim'], data['auc'], label=dataset, alpha=0.6, s=50)
axes[1].set_xlabel('Hidden Dimensions')
axes[1].set_ylabel('AUC')
axes[1].set_title('AUC vs. Hidden Dimensions')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Layers vs AUC
for dataset in df['Dataset'].unique():
    data = df[df['Dataset'] == dataset].dropna(subset=['num_layers', 'auc'])
    if len(data) > 0:
        axes[2].scatter(data['num_layers'], data['auc'], label=dataset, alpha=0.6, s=50)
axes[2].set_xlabel('Number of Layers')
axes[2].set_ylabel('AUC')
axes[2].set_title('AUC vs. Number of Layers')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_parameter_impact.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'figure_parameter_impact.pdf'), bbox_inches='tight')
print("✓ Created: figure_parameter_impact")
plt.close()

# Figure 2: Resource overhead
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training time vs AUC
for dataset in df['Dataset'].unique():
    data = df[df['Dataset'] == dataset].dropna(subset=['training_time', 'auc', 'memory_usage'])
    if len(data) > 0:
        scatter = axes[0].scatter(data['training_time'], data['auc'], 
                                 s=data['memory_usage']/20, label=dataset, alpha=0.6)
axes[0].set_xlabel('Training Time (s)')
axes[0].set_ylabel('AUC')
axes[0].set_title('Performance vs. Training Time')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Memory vs F1
for dataset in df['Dataset'].unique():
    data = df[df['Dataset'] == dataset].dropna(subset=['memory_usage', 'f1_score', 'training_time'])
    if len(data) > 0:
        scatter = axes[1].scatter(data['memory_usage'], data['f1_score'], 
                                 s=data['training_time']*2, label=dataset, alpha=0.6)
axes[1].set_xlabel('Memory Usage (MB)')
axes[1].set_ylabel('F1-Score')
axes[1].set_title('Performance vs. Memory Usage')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_resource_overhead.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'figure_resource_overhead.pdf'), bbox_inches='tight')
print("✓ Created: figure_resource_overhead")
plt.close()

# Figure 3: Best configurations comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(best_summary))
width = 0.35

ax.bar(x - width/2, best_summary['auc'], width, label='AUC', alpha=0.8)
ax.bar(x + width/2, best_summary['f1_score'], width, label='F1-Score', alpha=0.8)

ax.set_ylabel('Score')
ax.set_title('Best Configuration Performance per Dataset')
ax.set_xticks(x)
ax.set_xticklabels(best_summary['Dataset'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.05])

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_best_configs.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'figure_best_configs.pdf'), bbox_inches='tight')
print("✓ Created: figure_best_configs")
plt.close()

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nAll results saved to: {output_dir}")
print("\nFiles created:")
print("  Tables:")
print("    - table_all_results.csv/tex")
print("    - table_best_configs.csv/tex")
print("    - table_statistics.csv")
print("  Figures:")
print("    - figure_parameter_impact.png/pdf")
print("    - figure_resource_overhead.png/pdf")
print("    - figure_best_configs.png/pdf")
print("\nBest configurations:")
print(best_summary[['Dataset', 'epochs', 'hidden_dim', 'num_layers', 'auc', 'f1_score']].to_string(index=False))
