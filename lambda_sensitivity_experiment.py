"""
Lambda Sensitivity Experiment Runner
Tests different lambda values for loss weighting: loss = L(features) + λ * L(structural)
"""

import os
import sys
import torch
import warnings
import pandas as pd
from tqdm import tqdm
from utils.config import build_args
from model.autoencoder_graphsage_denosing import build_model
from utils.utils import set_random_seed, create_optimizer
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from torch.utils.data.sampler import SubsetRandomSampler
from dgl.dataloading import GraphDataLoader
from model.train import batch_level_train
import random

warnings.filterwarnings('ignore')

# Lambda values to test
LAMBDA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

# Output directory
OUTPUT_DIR = './lambda_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_dataloaders(entries, batch_size):
    """Create dataloader for batch-level training"""
    random.shuffle(entries)
    train_idx = torch.arange(len(entries))
    train_sampler = SubsetRandomSampler(train_idx)
    train_loader = GraphDataLoader(entries, batch_size=batch_size, sampler=train_sampler)
    return train_loader


def train_with_lambda(args, lambda_value, dataset_name, device):
    """Train model with specific lambda value"""
    print(f"\n{'='*80}")
    print(f"Training {dataset_name} with λ={lambda_value}")
    print(f"{'='*80}")
    
    # Set lambda in args
    args.lambda_weight = lambda_value
    set_random_seed(0)
    
    # Load dataset and train
    if dataset_name in ['streamspot', 'wget']:
        batch_size = 12 if dataset_name == 'streamspot' else 1
        dataset = load_batch_level_dataset(dataset_name)
        n_node_feat = dataset['n_feat']
        n_edge_feat = dataset['e_feat']
        graphs = dataset['dataset']
        train_index = dataset['train_index']
        
        args.n_dim = n_node_feat
        args.e_dim = n_edge_feat
        
        model = build_model(args)
        model = model.to(device)
        optimizer = create_optimizer(args.optimizer, model, args.lr, args.weight_decay)
        
        model = batch_level_train(model, graphs, extract_dataloaders(train_index, batch_size),
                                  optimizer, args.max_epoch, device, args.n_dim, args.e_dim)
        
        # Save checkpoint
        checkpoint_path = os.path.join(OUTPUT_DIR, f'checkpoint_{dataset_name}_lambda_{lambda_value}.pt')
        torch.save(model.state_dict(), checkpoint_path)
        print(f"✓ Saved checkpoint: {checkpoint_path}")
        
    else:  # entity-level dataset (trace)
        metadata = load_metadata(dataset_name)
        args.n_dim = metadata['node_feature_dim']
        args.e_dim = metadata['edge_feature_dim']
        
        model = build_model(args)
        model = model.to(device)
        model.train()
        optimizer = create_optimizer(args.optimizer, model, args.lr, args.weight_decay)
        
        epoch_iter = tqdm(range(args.max_epoch), desc=f"λ={lambda_value}")
        n_train = metadata['n_train']
        
        for epoch in epoch_iter:
            epoch_loss = 0.0
            for i in range(n_train):
                g = load_entity_level_dataset(dataset_name, 'train', i).to(device)
                model.train()
                loss = model(g)
                loss /= n_train
                optimizer.zero_grad()
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()
                
                # Clean up memory to prevent OOM
                del g, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            epoch_iter.set_description(f"λ={lambda_value} | Epoch {epoch} | loss: {epoch_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(OUTPUT_DIR, f'checkpoint_{dataset_name}_lambda_{lambda_value}.pt')
        torch.save(model.state_dict(), checkpoint_path)
        print(f"✓ Saved checkpoint: {checkpoint_path}")
        
        # Clean up evaluation cache
        save_dict_path = f'./eval_result/distance_save_{dataset_name}.pkl'
        if os.path.exists(save_dict_path):
            os.unlink(save_dict_path)
    
    return model


def main():
    """Run lambda sensitivity experiments"""
    args = build_args()
    device = args.device if args.device >= 0 else "cpu"
    
    # Datasets to test
    datasets = ['streamspot', 'wget', 'trace']
    
    # Helper to set defaults
    def set_default(args, key, value):
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    
    # Create results summary
    results_summary = []
    
    for dataset_name in datasets:
        print(f"\n{'#'*80}")
        print(f"# DATASET: {dataset_name.upper()}")
        print(f"{'#'*80}")
        
        # Set dataset-specific hyperparameters (from best configs in sensitivity study)
        # Force set values to avoid parameter leakage between datasets
        if dataset_name == 'streamspot':
            args.num_hidden = 256
            args.max_epoch = 5
            args.num_layers = 4
        elif dataset_name == 'wget':
            args.num_hidden = 128
            args.max_epoch = 2
            args.num_layers = 4
        elif dataset_name == 'trace':
            args.num_hidden = 64
            args.max_epoch = 50
            args.num_layers = 3
        
        args.dataset = dataset_name
        
        for lambda_value in LAMBDA_VALUES:
            try:
                model = train_with_lambda(args, lambda_value, dataset_name, device)
                
                # Record experiment
                results_summary.append({
                    'dataset': dataset_name,
                    'lambda': lambda_value,
                    'epochs': args.max_epoch,
                    'hidden_dim': args.num_hidden,
                    'num_layers': args.num_layers,
                    'status': 'completed',
                    'checkpoint': f'checkpoint_{dataset_name}_lambda_{lambda_value}.pt'
                })
                
                # Clean up
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                print(f"✗ Error with λ={lambda_value} on {dataset_name}: {e}")
                results_summary.append({
                    'dataset': dataset_name,
                    'lambda': lambda_value,
                    'epochs': args.max_epoch,
                    'hidden_dim': args.num_hidden,
                    'num_layers': args.num_layers,
                    'status': f'failed: {str(e)}',
                    'checkpoint': None
                })
    
    # Save results summary
    summary_df = pd.DataFrame(results_summary)
    summary_path = os.path.join(OUTPUT_DIR, 'lambda_experiments_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\n{'='*80}")
    print(f"EXPERIMENTS COMPLETE")
    print(f"{'='*80}")
    print(f"Summary saved to: {summary_path}")
    print(f"\nResults:")
    print(summary_df.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("Next step: Run evaluation on the checkpoints using diy_eval.py")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
