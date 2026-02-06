"""
Lambda Sensitivity Results Analyzer
Analyzes results from lambda parameter study and generates tables/figures
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Configuration
base_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE'
results_dir = os.path.join(base_dir, 'lambda_results')
output_dir = os.path.join(base_dir, 'lambda_analysis')
os.makedirs(output_dir, exist_ok=True)

# Matplotlib settings
plt.rcParams.update({
    'figure.dpi': 300,
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'lines.linewidth': 2.5,
    'lines.markersize': 8
})

print("="*80)
print("LAMBDA SENSITIVITY ANALYSIS")
print("="*80)

# Load results - batch evaluation creates lambda_evaluation_results.csv
results_file = os.path.join(results_dir, 'lambda_evaluation_results.csv')

if not os.path.exists(results_file):
    print("\n⚠ No evaluation results found!")
    print("Please run batch evaluation first:")
    print("  python batch_evaluate_lambda.py")
    exit(1)

# Load the results
combined_df = pd.read_csv(results_file)
combined_df = combined_df.sort_values(['dataset', 'lambda'])

print(f"\nLoaded {len(combined_df)} results across {len(combined_df['dataset'].unique())} datasets")
print(f"Lambda values tested: {sorted(combined_df['lambda'].unique())}")

# Save combined results
combined_df.to_csv(os.path.join(output_dir, 'lambda_all_results.csv'), index=False)

##############################################################################
# TABLES
##############################################################################

print("\n" + "="*80)
print("CREATING TABLES")
print("="*80)

# Table 1: Comprehensive results
metrics_cols = ['dataset', 'lambda', 'auc', 'f1_score', 'precision', 'recall', 
                'training_time', 'training_memory_usage']
available_cols = [col for col in metrics_cols if col in combined_df.columns]

table1 = combined_df[available_cols].sort_values(['dataset', 'lambda'])
table1.to_csv(os.path.join(output_dir, 'table_lambda_comprehensive.csv'), index=False)
table1.to_latex(os.path.join(output_dir, 'table_lambda_comprehensive.tex'), 
                index=False, float_format="%.4f")
print("✓ Created: table_lambda_comprehensive.csv/tex")

# Table 2: Best lambda per dataset
best_per_dataset = combined_df.loc[combined_df.groupby('dataset')['auc'].idxmax()]
table2 = best_per_dataset[available_cols]
table2.to_csv(os.path.join(output_dir, 'table_lambda_best.csv'), index=False)
table2.to_latex(os.path.join(output_dir, 'table_lambda_best.tex'), 
               index=False, float_format="%.4f")
print("✓ Created: table_lambda_best.csv/tex")

print("\nBest Lambda Values:")
print(table2[['dataset', 'lambda', 'auc', 'f1_score']].to_string(index=False))

##############################################################################
# FIGURES
##############################################################################

print("\n" + "="*80)
print("CREATING FIGURES")
print("="*80)

# Figure 1: Lambda vs Performance for each dataset
datasets = combined_df['dataset'].unique()
n_datasets = len(datasets)

fig, axes = plt.subplots(1, n_datasets, figsize=(max(15, n_datasets*5), 4))
if n_datasets == 1:
    axes = [axes]

for idx, dataset in enumerate(datasets):
    data = combined_df[combined_df['dataset'] == dataset].sort_values('lambda')
    ax = axes[idx]
    
    if 'auc' in data.columns and 'f1_score' in data.columns:
        ax.plot(data['lambda'], data['auc'], 'o-', label='AUC', 
               color='#2E86AB', linewidth=2.5, markersize=8)
        ax.plot(data['lambda'], data['f1_score'], 's-', label='F1-Score', 
               color='#A23B72', linewidth=2.5, markersize=8)
    
    ax.set_xlabel('Lambda (λ)', fontweight='bold')
    ax.set_ylabel('Performance Score', fontweight='bold')
    ax.set_title(f'{dataset.capitalize()} Dataset', fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xscale('log')
    ax.set_ylim([0, 1.05])
    ax.axvline(x=1.0, color='red', linestyle=':', alpha=0.5, label='λ=1.0 (default)')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_lambda_performance.png'), 
           dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'figure_lambda_performance.pdf'), 
           bbox_inches='tight')
print("✓ Created: figure_lambda_performance")
plt.close()

# Figure 2: Performance comparison across datasets
if 'auc' in combined_df.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    lambda_values = sorted(combined_df['lambda'].unique())
    x = np.arange(len(lambda_values))
    width = 0.25
    
    for idx, dataset in enumerate(datasets):
        data = combined_df[combined_df['dataset'] == dataset].sort_values('lambda')
        offset = (idx - len(datasets)/2) * width
        ax.bar(x + offset, data['auc'], width, label=dataset.capitalize(), alpha=0.8)
    
    ax.set_xlabel('Lambda (λ)', fontweight='bold')
    ax.set_ylabel('AUC', fontweight='bold')
    ax.set_title('AUC Comparison Across Lambda Values', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{lv}' for lv in lambda_values])
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure_lambda_comparison.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure_lambda_comparison.pdf'), 
               bbox_inches='tight')
    print("✓ Created: figure_lambda_comparison")
    plt.close()

# Figure 3: Lambda sensitivity heatmap
if len(datasets) > 1 and 'auc' in combined_df.columns:
    pivot_data = combined_df.pivot(index='dataset', columns='lambda', values='auc')
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(datasets)*1.5)))
    im = ax.imshow(pivot_data.values, cmap='RdYlGn', aspect='auto', vmin=0.5, vmax=1.0)
    
    ax.set_xticks(np.arange(len(pivot_data.columns)))
    ax.set_yticks(np.arange(len(pivot_data.index)))
    ax.set_xticklabels(pivot_data.columns)
    ax.set_yticklabels(pivot_data.index)
    
    ax.set_xlabel('Lambda (λ)', fontweight='bold')
    ax.set_ylabel('Dataset', fontweight='bold')
    ax.set_title('AUC Heatmap: Lambda Sensitivity', fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('AUC', rotation=270, labelpad=20, fontweight='bold')
    
    # Add text annotations
    for i in range(len(pivot_data.index)):
        for j in range(len(pivot_data.columns)):
            if not np.isnan(pivot_data.values[i, j]):
                text = ax.text(j, i, f'{pivot_data.values[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'figure_lambda_heatmap.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'figure_lambda_heatmap.pdf'), 
               bbox_inches='tight')
    print("✓ Created: figure_lambda_heatmap")
    plt.close()

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"All results saved to: {output_dir}")
print("\nGenerated Files:")
print("  Tables:")
print("    - table_lambda_comprehensive.csv/tex")
print("    - table_lambda_best.csv/tex")
print("  Figures:")
print("    - figure_lambda_performance.png/pdf")
print("    - figure_lambda_comparison.png/pdf")
print("    - figure_lambda_heatmap.png/pdf")
