"""
Noise Rate Sensitivity Analysis - Generate Figures and Tables
Creates publication-quality visualizations and LaTeX tables
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import re
from pathlib import Path

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9

# Load data
data_file = './noiserate_study/noiserate_summary_20260109_130800.csv'
df = pd.read_csv(data_file)

print(f"Loaded {len(df)} experiments")
print(f"Datasets: {df['Dataset'].unique()}")

# Extract noise_rate from Method column
df['noise_rate'] = df['Method'].apply(
    lambda x: int(re.search(r'noiserate_(\d+)', x).group(1)) if re.search(r'noiserate_(\d+)', x) else 50
)

# Create output directory
output_dir = Path('./noiserate_analysis')
output_dir.mkdir(exist_ok=True)

print("\nGenerating analysis...")

# ============================================================================
# FIGURE 1: Noise Rate vs AUC (All Datasets)
# ============================================================================
plt.figure(figsize=(10, 6))
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset].sort_values('noise_rate')
    plt.plot(subset['noise_rate'], subset['AUC'], marker='o', linewidth=2, 
             markersize=8, label=dataset.capitalize(), alpha=0.8)

plt.xlabel('Noise Rate (%)', fontweight='bold')
plt.ylabel('AUC Score', fontweight='bold')
plt.title('Impact of Noise Rate on Detection Performance', fontweight='bold', pad=15)
plt.legend(title='Dataset', frameon=True, shadow=True)
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(output_dir / 'fig1_noiserate_vs_auc.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig1_noiserate_vs_auc.pdf', bbox_inches='tight')
print("✓ Generated Figure 1: Noise Rate vs AUC")
plt.close()

# ============================================================================
# FIGURE 2: Noise Rate vs F1 Score
# ============================================================================
plt.figure(figsize=(10, 6))
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset].sort_values('noise_rate')
    plt.plot(subset['noise_rate'], subset['F1'], marker='s', linewidth=2,
             markersize=8, label=dataset.capitalize(), alpha=0.8)

plt.xlabel('Noise Rate (%)', fontweight='bold')
plt.ylabel('F1 Score', fontweight='bold')
plt.title('Impact of Noise Rate on F1 Score', fontweight='bold', pad=15)
plt.legend(title='Dataset', frameon=True, shadow=True)
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(output_dir / 'fig2_noiserate_vs_f1.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig2_noiserate_vs_f1.pdf', bbox_inches='tight')
print("✓ Generated Figure 2: Noise Rate vs F1")
plt.close()

# ============================================================================
# FIGURE 3: Heatmap - Performance across Datasets and Noise Rates
# ============================================================================
pivot_auc = df.pivot(index='Dataset', columns='noise_rate', values='AUC')
plt.figure(figsize=(12, 4))
sns.heatmap(pivot_auc, annot=True, fmt='.4f', cmap='RdYlGn', 
            cbar_kws={'label': 'AUC Score'}, linewidths=0.5)
plt.xlabel('Noise Rate (%)', fontweight='bold')
plt.ylabel('Dataset', fontweight='bold')
plt.title('AUC Heatmap: Dataset × Noise Rate', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(output_dir / 'fig3_auc_heatmap.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig3_auc_heatmap.pdf', bbox_inches='tight')
print("✓ Generated Figure 3: AUC Heatmap")
plt.close()

# ============================================================================
# FIGURE 4: Training Time vs Noise Rate
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training Time
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset].sort_values('noise_rate')
    axes[0].plot(subset['noise_rate'], subset['Training Time (s)'], 
                 marker='o', linewidth=2, markersize=8, 
                 label=dataset.capitalize(), alpha=0.8)

axes[0].set_xlabel('Noise Rate (%)', fontweight='bold')
axes[0].set_ylabel('Training Time (seconds)', fontweight='bold')
axes[0].set_title('Training Time vs Noise Rate', fontweight='bold')
axes[0].legend(title='Dataset')
axes[0].grid(True, alpha=0.3, linestyle='--')

# Evaluation Time
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset].sort_values('noise_rate')
    axes[1].plot(subset['noise_rate'], subset['Evaluation Time (s)'],
                 marker='s', linewidth=2, markersize=8,
                 label=dataset.capitalize(), alpha=0.8)

axes[1].set_xlabel('Noise Rate (%)', fontweight='bold')
axes[1].set_ylabel('Evaluation Time (seconds)', fontweight='bold')
axes[1].set_title('Evaluation Time vs Noise Rate', fontweight='bold')
axes[1].legend(title='Dataset')
axes[1].grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(output_dir / 'fig4_time_analysis.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig4_time_analysis.pdf', bbox_inches='tight')
print("✓ Generated Figure 4: Time Analysis")
plt.close()

# ============================================================================
# FIGURE 5: Box Plot - Performance Distribution
# ============================================================================
plt.figure(figsize=(12, 6))
df_melted = df.melt(id_vars=['Dataset', 'noise_rate'], 
                    value_vars=['Precision', 'Recall', 'F1', 'Accuracy'],
                    var_name='Metric', value_name='Score')
sns.boxplot(data=df_melted, x='Metric', y='Score', hue='Dataset')
plt.xlabel('Performance Metric', fontweight='bold')
plt.ylabel('Score', fontweight='bold')
plt.title('Performance Metrics Distribution Across Noise Rates', fontweight='bold', pad=15)
plt.legend(title='Dataset', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(output_dir / 'fig5_metrics_boxplot.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'fig5_metrics_boxplot.pdf', bbox_inches='tight')
print("✓ Generated Figure 5: Metrics Box Plot")
plt.close()

# ============================================================================
# TABLE 1: Summary Statistics (LaTeX)
# ============================================================================
summary_stats = df.groupby('Dataset').agg({
    'AUC': ['mean', 'std', 'min', 'max'],
    'F1': ['mean', 'std', 'min', 'max'],
    'Training Time (s)': ['mean', 'std'],
    'Evaluation Time (s)': ['mean', 'std']
}).round(4)

latex_table1 = summary_stats.to_latex(
    caption='Summary Statistics Across All Noise Rates',
    label='tab:noiserate_summary',
    float_format='%.4f'
)

with open(output_dir / 'table1_summary_stats.tex', 'w') as f:
    f.write(latex_table1)
print("✓ Generated Table 1: Summary Statistics (LaTeX)")

# ============================================================================
# TABLE 2: Best Noise Rate per Dataset (LaTeX)
# ============================================================================
best_configs = []
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset]
    best_idx = subset['AUC'].idxmax()
    best_row = subset.loc[best_idx]
    best_configs.append({
        'Dataset': dataset.capitalize(),
        'Optimal Noise Rate (%)': best_row['noise_rate'],
        'AUC': f"{best_row['AUC']:.4f}",
        'F1': f"{best_row['F1']:.4f}",
        'Precision': f"{best_row['Precision']:.4f}",
        'Recall': f"{best_row['Recall']:.4f}",
        'Training Time (s)': f"{best_row['Training Time (s)']:.2f}"
    })

best_df = pd.DataFrame(best_configs)
latex_table2 = best_df.to_latex(
    index=False,
    caption='Optimal Noise Rate Configuration per Dataset',
    label='tab:optimal_noiserate',
    escape=False
)

with open(output_dir / 'table2_optimal_configs.tex', 'w') as f:
    f.write(latex_table2)
print("✓ Generated Table 2: Optimal Configurations (LaTeX)")

# ============================================================================
# TABLE 3: Full Results (LaTeX)
# ============================================================================
# Select key columns for compact table
results_table = df[['Dataset', 'noise_rate', 'AUC', 'F1', 'Precision', 'Recall', 
                     'Training Time (s)', 'Evaluation Time (s)']].copy()
results_table['Dataset'] = results_table['Dataset'].str.capitalize()
results_table = results_table.round(4)

latex_table3 = results_table.to_latex(
    index=False,
    caption='Complete Noise Rate Sensitivity Study Results',
    label='tab:noiserate_full',
    float_format='%.4f',
    column_format='l|c|cccc|cc'
)

with open(output_dir / 'table3_full_results.tex', 'w') as f:
    f.write(latex_table3)
print("✓ Generated Table 3: Full Results (LaTeX)")

# ============================================================================
# Generate Summary Report
# ============================================================================
report = f"""
# Noise Rate Sensitivity Analysis Report

## Summary Statistics

Total Experiments: {len(df)}
Datasets: {', '.join(df['Dataset'].unique())}
Noise Rates Tested: {sorted(df['noise_rate'].unique())}

## Key Findings

"""

for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset]
    best_idx = subset['AUC'].idxmax()
    worst_idx = subset['AUC'].idxmin()
    
    best = subset.loc[best_idx]
    worst = subset.loc[worst_idx]
    
    improvement = ((best['AUC'] - worst['AUC']) / worst['AUC'] * 100)
    
    report += f"""
### {dataset.capitalize()}
- Best Noise Rate: {best['noise_rate']}% (AUC: {best['AUC']:.4f})
- Worst Noise Rate: {worst['noise_rate']}% (AUC: {worst['AUC']:.4f})
- Performance Range: {improvement:.2f}% improvement
- Mean AUC: {subset['AUC'].mean():.4f} ± {subset['AUC'].std():.4f}
- Mean Training Time: {subset['Training Time (s)'].mean():.2f}s ± {subset['Training Time (s)'].std():.2f}s
"""

report += """
## Output Files

### Figures (PNG + PDF)
1. `fig1_noiserate_vs_auc`: Line plot showing AUC vs noise rate
2. `fig2_noiserate_vs_f1`: Line plot showing F1 vs noise rate  
3. `fig3_auc_heatmap`: Heatmap of AUC across datasets and noise rates
4. `fig4_time_analysis`: Training and evaluation time analysis
5. `fig5_metrics_boxplot`: Distribution of performance metrics

### Tables (LaTeX)
1. `table1_summary_stats.tex`: Summary statistics across all noise rates
2. `table2_optimal_configs.tex`: Optimal noise rate per dataset
3. `table3_full_results.tex`: Complete experimental results

## Recommendations

Based on the analysis:
"""

# Add dataset-specific recommendations
for dataset in df['Dataset'].unique():
    subset = df[df['Dataset'] == dataset]
    best_idx = subset['AUC'].idxmax()
    best = subset.loc[best_idx]
    report += f"- **{dataset.capitalize()}**: Use {best['noise_rate']}% noise rate for optimal performance\n"

with open(output_dir / 'ANALYSIS_REPORT.md', 'w') as f:
    f.write(report)
print("✓ Generated Analysis Report")

# Also save as CSV for easy reference
best_df.to_csv(output_dir / 'optimal_configurations.csv', index=False)
results_table.to_csv(output_dir / 'full_results.csv', index=False)

print("\n" + "="*60)
print("Analysis Complete!")
print("="*60)
print(f"\nOutput directory: {output_dir.absolute()}")
print("\nGenerated files:")
print("  - 5 figures (PNG + PDF formats)")
print("  - 3 LaTeX tables")
print("  - 1 markdown report")
print("  - 2 CSV files")
print("\nYou can now use these figures and tables in your paper!")
