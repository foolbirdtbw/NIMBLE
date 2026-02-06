import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style for publication-quality figures
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

# Directory containing all experimental results
base_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\final_test'
output_dir = r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\experiment_results'
os.makedirs(output_dir, exist_ok=True)

# Collect all metrics
all_data = []

for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.endswith('_metrics.csv'):
            filepath = os.path.join(root, file)
            experiment_name = os.path.basename(root).replace('eval_metrics', '').strip()
            if not experiment_name:
                experiment_name = os.path.basename(os.path.dirname(root))
            
            try:
                df = pd.read_csv(filepath)
                df['experiment'] = experiment_name
                all_data.append(df)
                print(f"Loaded: {experiment_name}")
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

# Combine all data
combined_df = pd.concat(all_data, ignore_index=True)

# Save combined data
combined_df.to_csv(os.path.join(output_dir, 'all_experiments_combined.csv'), index=False)
print(f"\nCombined data shape: {combined_df.shape}")
print(f"\nExperiments found: {combined_df['experiment'].unique()}")
print(f"\nDatasets: {combined_df['dataset'].unique()}")

# Display summary
print("\n" + "="*80)
print("COMBINED DATA PREVIEW")
print("="*80)
print(combined_df.to_string())

# Calculate precision, recall, F1-score
combined_df['precision'] = combined_df['tp'] / (combined_df['tp'] + combined_df['fp'])
combined_df['recall'] = combined_df['tp'] / (combined_df['tp'] + combined_df['fn'])
combined_df['f1_score'] = 2 * (combined_df['precision'] * combined_df['recall']) / (combined_df['precision'] + combined_df['recall'])
combined_df['accuracy'] = (combined_df['tp'] + combined_df['tn']) / (combined_df['tp'] + combined_df['tn'] + combined_df['fp'] + combined_df['fn'])

# Save enriched data
combined_df.to_csv(os.path.join(output_dir, 'all_experiments_with_metrics.csv'), index=False)

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"Results saved to: {output_dir}")
