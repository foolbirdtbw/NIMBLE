"""
Noise Rate (k) Parameter Sensitivity Study
Tests different noise_rate values while keeping other params at optimal baseline
"""
import sys
sys.path.insert(0, '.')

from comprehensive_test import ModelEvaluator, generate_report
import pandas as pd
from datetime import datetime
import os

# Dataset-specific configurations with ONLY noise_rate variations
configs = [
    {
        'dataset': 'streamspot',
        'base': {'h': 256, 'l': 4, 'e': 5},  # Optimal baseline
        'noise_rates': [10, 20, 30, 40, 50, 60, 70, 80, 90]  # Test range
    },
    {
        'dataset': 'wget',
        'base': {'h': 256, 'l': 4, 'e': 2},
        'noise_rates': [10, 20, 30, 40, 50, 60, 70, 80, 90]
    },
    {
        'dataset': 'trace',
        'base': {'h': 64, 'l': 3, 'e': 50},
        'noise_rates': [10, 20, 30, 40, 50, 60, 70, 80, 90]
    }
]

all_results = []

print("=" * 60)
print("Noise Rate (k) Parameter Sensitivity Study")
print("=" * 60)

for config in configs:
    dataset = config['dataset']
    base = config['base']
    noise_rates = config['noise_rates']
    
    methods = []
    
    # Generate method names with dataset prefix to avoid conflicts
    for k in noise_rates:
        # Include dataset name in method to make it unique
        m = f"{dataset}_epochs{base['e']}_hiddendim_{base['h']}_numlayers_{base['l']}_noiserate_{k}"
        methods.append(m)
    
    print(f"\n[{dataset.upper()}] Testing {len(noise_rates)} noise_rate values: {noise_rates}")
    print(f"Baseline: H={base['h']}, L={base['l']}, E={base['e']}")
    
    # Use separate directory for noise rate study
    evaluator = ModelEvaluator(
        datasets=[dataset],
        methods=methods,
        base_dir_name='noiserate_study'  # Separate folder
    )
    
    evaluator.run()
    df = evaluator.save_results()
    all_results.append(df)

# Combine and save results
print("\n" + "=" * 60)
print("Combining results...")
full_df = pd.concat(all_results, ignore_index=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
summary_path = os.path.join('.', 'noiserate_study', f"noiserate_summary_{timestamp}.csv")
full_df.to_csv(summary_path, index=False)

print(f"Results saved to: {summary_path}")

# Generate report
print("\nGenerating plots and tables...")
generate_report(full_df)

print("\n" + "=" * 60)
print("Noise Rate Study Complete!")
print("=" * 60)
print(f"\nResults directory: ./noiserate_study/")
print(f"Report directory: ./report/")
