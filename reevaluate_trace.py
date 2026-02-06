"""
Quick Re-evaluation Script for Trace Dataset Only
Fixes the cache issue by re-evaluating all trace checkpoints
"""

import os
import pandas as pd
import torch
from batch_evaluate_lambda import evaluate_checkpoint
from utils.config import build_args

# Configuration
RESULTS_DIR = './lambda_results'
LAMBDA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

print("="*80)
print("RE-EVALUATING TRACE CHECKPOINTS (Cache Fix)")
print("="*80)
print("\nThis will re-evaluate all 6 trace checkpoints with cache properly cleared.")
print("Previous identical results were due to cache reuse.\n")

# Initialize args
args = build_args()

# Re-evaluate all trace checkpoints
trace_results = []

for lambda_val in LAMBDA_VALUES:
    checkpoint = f'checkpoint_trace_lambda_{lambda_val}.pt'
    result = evaluate_checkpoint('trace', lambda_val, checkpoint, args)
    trace_results.append(result)
    
    # Clean up
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Create DataFrame
trace_df = pd.DataFrame(trace_results)

# Calculate derived metrics (if not already done)
if 'precision' not in trace_df.columns:
    trace_df['precision'] = trace_df['tp'] / (trace_df['tp'] + trace_df['fp'])
    trace_df['recall'] = trace_df['tp'] / (trace_df['tp'] + trace_df['fn'])
    trace_df['f1_score'] = 2 * (trace_df['precision'] * trace_df['recall']) / (trace_df['precision'] + trace_df['recall'])
    trace_df['accuracy'] = (trace_df['tp'] + trace_df['tn']) / (trace_df['tp'] + trace_df['tn'] + trace_df['fp'] + trace_df['fn'])

# Save results
output_file = os.path.join(RESULTS_DIR, 'trace_reevaluation_results.csv')
trace_df.to_csv(output_file, index=False)

print("\n" + "="*80)
print("RE-EVALUATION COMPLETE")
print("="*80)
print(f"\nResults saved to: {output_file}")

# Display results
print("\nTrace Lambda Sensitivity Results:")
print(trace_df[['lambda', 'auc', 'f1_score', 'precision', 'recall']].to_string(index=False))

# Find best
best_idx = trace_df['auc'].idxmax()
print(f"\nBest configuration:")
print(f"  Lambda: {trace_df.loc[best_idx, 'lambda']}")
print(f"  AUC: {trace_df.loc[best_idx, 'auc']:.4f}")
print(f"  F1: {trace_df.loc[best_idx, 'f1_score']:.4f}")

# Load original full results and update trace entries
full_results_file = os.path.join(RESULTS_DIR, 'lambda_evaluation_results.csv')
if os.path.exists(full_results_file):
    full_df = pd.read_csv(full_results_file)
    
    # Remove old trace results
    full_df = full_df[full_df['dataset'] != 'trace']
    
    # Add new trace results
    full_df = pd.concat([full_df, trace_df], ignore_index=True)
    full_df = full_df.sort_values(['dataset', 'lambda'])
    
    # Save updated full results
    full_df.to_csv(full_results_file, index=False)
    print(f"\n✓ Updated full results file: {full_results_file}")
    print("\nYou can now run: python analyze_lambda_results.py")
