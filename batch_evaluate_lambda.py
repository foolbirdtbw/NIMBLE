"""
Batch Evaluation Script for Lambda Experiments
Automatically evaluates all 18 lambda checkpoints and saves metrics
"""

import os
import pandas as pd
import torch
import warnings
from typing import Dict, Any
from tqdm import tqdm

from utils.config import build_args
from diy_eval import main as eval_main

warnings.filterwarnings('ignore')

# Configuration
RESULTS_DIR = './lambda_results'
SUMMARY_FILE = os.path.join(RESULTS_DIR, 'lambda_experiments_summary.csv')
OUTPUT_DIR = RESULTS_DIR


def evaluate_checkpoint(dataset: str, lambda_value: float, checkpoint_path: str, args) -> Dict[str, Any]:
    """
    Evaluate a single checkpoint
    
    Args:
        dataset: Dataset name
        lambda_value: Lambda value used for this checkpoint
        checkpoint_path: Path to checkpoint file
        args: Arguments object
        
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\n{'='*80}")
    print(f"Evaluating: {dataset} | λ={lambda_value}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*80}")
    
    # Set dataset in args
    args.dataset = dataset
    
    # Set model parameters based on dataset
    if dataset == 'streamspot':
        args.num_hidden = 256
        args.num_layers = 4
    elif dataset == 'wget':
        args.num_hidden = 128
        args.num_layers = 4
    elif dataset == 'trace':
        args.num_hidden = 64
        args.num_layers = 3
    
    # Full checkpoint path
    full_checkpoint_path = os.path.join(RESULTS_DIR, checkpoint_path)
    
    # CRITICAL: Delete cache file to prevent reusing results from previous lambda evaluations
    # The KNN evaluation uses ./eval_result/distance_save_{dataset}.pkl as cache
    cache_path = f'./eval_result/distance_save_{dataset}.pkl'
    if os.path.exists(cache_path):
        os.unlink(cache_path)
        print(f"✓ Deleted cache: {cache_path}")
    
    try:
        # Run evaluation
        result = eval_main(args, method_name=None, checkpoint_path=full_checkpoint_path)
        
        # Add metadata
        result['dataset'] = dataset
        result['lambda'] = lambda_value
        result['checkpoint'] = checkpoint_path
        result['status'] = 'success'
        
        print(f"✓ AUC: {result.get('auc', 'N/A'):.4f} | F1: Calculated from metrics")
        
        return result
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return {
            'dataset': dataset,
            'lambda': lambda_value,
            'checkpoint': checkpoint_path,
            'status': f'error: {str(e)}',
            'auc': float('nan'),
            'std': float('nan'),
            'tp': float('nan'),
            'fp': float('nan'),
            'tn': float('nan'),
            'fn': float('nan')
        }


def calculate_derived_metrics(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate precision, recall, F1-score, and accuracy from confusion matrix
    
    Args:
        results_df: DataFrame with TP, FP, TN, FN columns
        
    Returns:
        DataFrame with additional metric columns
    """
    # Calculate metrics
    results_df['precision'] = results_df['tp'] / (results_df['tp'] + results_df['fp'])
    results_df['recall'] = results_df['tp'] / (results_df['tp'] + results_df['fn'])
    results_df['f1_score'] = 2 * (results_df['precision'] * results_df['recall']) / (results_df['precision'] + results_df['recall'])
    results_df['accuracy'] = (results_df['tp'] + results_df['tn']) / (results_df['tp'] + results_df['tn'] + results_df['fp'] + results_df['fn'])
    results_df['fpr'] = results_df['fp'] / (results_df['fp'] + results_df['tn'])
    
    return results_df


def main():
    """Main batch evaluation function"""
    print("="*80)
    print("LAMBDA EXPERIMENTS BATCH EVALUATION")
    print("="*80)
    
    # Load summary of completed experiments
    if not os.path.exists(SUMMARY_FILE):
        print(f"Error: Summary file not found: {SUMMARY_FILE}")
        print("Please run lambda_sensitivity_experiment.py first!")
        return
    
    summary_df = pd.read_csv(SUMMARY_FILE)
    print(f"\nFound {len(summary_df)} experiments")
    
    # Filter for completed experiments only
    completed = summary_df[summary_df['status'] == 'completed'].copy()
    print(f"Evaluating {len(completed)} completed experiments")
    
    if len(completed) == 0:
        print("No completed experiments to evaluate!")
        return
    
    # Initialize args
    args = build_args()
    
    # Evaluate each checkpoint
    all_results = []
    
    for idx, row in tqdm(completed.iterrows(), total=len(completed), desc="Evaluating checkpoints"):
        dataset = row['dataset']
        lambda_val = row['lambda']
        checkpoint = row['checkpoint']
        
        result = evaluate_checkpoint(dataset, lambda_val, checkpoint, args)
        all_results.append(result)
        
        # Clean up memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Calculate derived metrics
    results_df = calculate_derived_metrics(results_df)
    
    # Reorder columns for better readability
    column_order = [
        'dataset', 'lambda', 'auc', 'std', 'precision', 'recall', 'f1_score', 
        'accuracy', 'fpr', 'tp', 'fp', 'tn', 'fn', 'checkpoint', 'status'
    ]
    results_df = results_df[[col for col in column_order if col in results_df.columns]]
    
    # Save results
    output_file = os.path.join(OUTPUT_DIR, 'lambda_evaluation_results.csv')
    results_df.to_csv(output_file, index=False)
    
    print("\n" + "="*80)
    print("BATCH EVALUATION COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {output_file}")
    print(f"\nSummary:")
    print(f"  Total evaluations: {len(results_df)}")
    print(f"  Successful: {len(results_df[results_df['status'] == 'success'])}")
    print(f"  Failed: {len(results_df[results_df['status'] != 'success'])}")
    
    # Show summary statistics by dataset
    print("\n" + "="*80)
    print("RESULTS BY DATASET")
    print("="*80)
    
    for dataset in results_df['dataset'].unique():
        data = results_df[results_df['dataset'] == dataset]
        print(f"\n{dataset.upper()}:")
        print(f"  Lambda values: {sorted(data['lambda'].unique())}")
        print(f"  AUC range: {data['auc'].min():.4f} - {data['auc'].max():.4f}")
        print(f"  Best λ: {data.loc[data['auc'].idxmax(), 'lambda']:.1f} (AUC={data['auc'].max():.4f})")
    
    # Display top results
    print("\n" + "="*80)
    print("TOP 5 CONFIGURATIONS BY AUC")
    print("="*80)
    top_5 = results_df.nlargest(5, 'auc')[['dataset', 'lambda', 'auc', 'f1_score', 'precision', 'recall']]
    print(top_5.to_string(index=False))
    
    print("\n" + "="*80)
    print("Next step: Run analyze_lambda_results.py to generate tables and figures")
    print("="*80)


if __name__ == '__main__':
    main()
