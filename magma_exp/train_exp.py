"""
magma_exp/train_exp.py
======================
Experiment training script for comparing SkipUpdate vs Adam on the NIMBLE GNN.

Reuses the original project's model and data loading without modifying any original files.

Usage (from project root):
    python magma_exp/train_exp.py --dataset streamspot --optimizer skipupdate
    python magma_exp/train_exp.py --dataset streamspot --optimizer adam
    python magma_exp/train_exp.py --dataset trace --optimizer skipupdate --max_epoch 10
"""

import os
import sys
import json
import random
import torch
import warnings
from tqdm import tqdm

# Ensure project root is on path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from model.autoencoder import build_model
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from utils.utils import set_random_seed
from torch.utils.data.sampler import SubsetRandomSampler
from dgl.dataloading import GraphDataLoader
from model.train import batch_level_train

from magma_exp.config import build_exp_args
from magma_exp.skip_update import SkipUpdateAdam

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Dataset-specific defaults (mirrors original train.py)
# ---------------------------------------------------------------------------
DATASET_DEFAULTS = {
    'streamspot': dict(num_hidden=256, max_epoch=5,  num_layers=4, batch_size=12),
    'wget':       dict(num_hidden=256, max_epoch=2,  num_layers=4, batch_size=1),
    'trace':      dict(num_hidden=64,  max_epoch=50, num_layers=3, batch_size=None),
}


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------
def create_optimizer(opt_name, model, lr, weight_decay, skip_prob=0.5, unbiased=True):
    """Create optimizer by name. Adds 'skipupdate' on top of the originals."""
    opt_lower = opt_name.lower()
    params = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)

    if opt_lower == "adam":
        return torch.optim.Adam(params, **opt_args)
    elif opt_lower == "adamw":
        return torch.optim.AdamW(params, **opt_args)
    elif opt_lower == "skipupdate":
        return SkipUpdateAdam(params, skip_prob=skip_prob,
                              unbiased_correction=unbiased, **opt_args)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}. Choose from: adam, adamw, skipupdate")


# ---------------------------------------------------------------------------
# Data loader helper
# ---------------------------------------------------------------------------
def extract_dataloaders(entries, batch_size):
    random.shuffle(entries)
    train_idx = torch.arange(len(entries))
    sampler = SubsetRandomSampler(train_idx)
    return GraphDataLoader(entries, batch_size=batch_size, sampler=sampler)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def run_training(args):
    """Train the model and return loss history."""
    # Setup device
    device = args.device if args.device >= 0 else "cpu"
    if isinstance(device, int):
        device = f"cuda:{device}" if torch.cuda.is_available() else "cpu"

    dataset_name = args.dataset
    defaults = DATASET_DEFAULTS[dataset_name]

    # Apply dataset defaults to args (not overriding user-specified values)
    args.num_hidden = defaults['num_hidden']
    args.num_layers = defaults['num_layers']
    if args.max_epoch < 0:
        args.max_epoch = defaults['max_epoch']

    set_random_seed(args.seed)

    # Experiment naming
    exp_name = args.exp_name or f"{dataset_name}_{args.optimizer}_lr{args.lr}_p{getattr(args, 'skip_prob', 'N/A')}"
    print(f"\n{'='*60}")
    print(f"  Experiment : {exp_name}")
    print(f"  Dataset    : {dataset_name}")
    print(f"  Optimizer  : {args.optimizer}")
    print(f"  LR         : {args.lr}")
    print(f"  Max Epoch  : {args.max_epoch}")
    print(f"  Device     : {device}")
    if args.optimizer == 'skipupdate':
        print(f"  skip_prob  : {args.skip_prob}   (scale = {1/args.skip_prob:.2f})")
    print(f"{'='*60}\n")

    # ---- Batch-level datasets (streamspot, wget) ----
    if dataset_name in ('streamspot', 'wget'):
        from utils.loaddata import transform_graph
        import dgl
        import numpy as np

        batch_size = defaults['batch_size']
        dataset = load_batch_level_dataset(dataset_name)
        args.n_dim = dataset['n_feat']
        args.e_dim = dataset['e_feat']
        graphs   = dataset['dataset']
        train_index = dataset['train_index']

        model = build_model(args).to(device)
        optimizer = create_optimizer(args.optimizer, model, args.lr, args.weight_decay,
                                     skip_prob=args.skip_prob,
                                     unbiased=args.unbiased_correction)

        epoch_iter = tqdm(range(args.max_epoch))
        loss_history = []
        for epoch in epoch_iter:
            model.train()
            loss_list = []
            loader = extract_dataloaders(list(train_index), batch_size)
            for _, batch in enumerate(loader):
                batch_g = [transform_graph(graphs[idx][0], args.n_dim, args.e_dim).to(device)
                           for idx in batch]
                batch_g = dgl.batch(batch_g)
                model.train()
                loss = model(batch_g)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_list.append(loss.item())
                del batch_g
            epoch_loss = float(np.mean(loss_list))
            loss_history.append(epoch_loss)
            epoch_iter.set_description(f"Epoch {epoch} | train_loss: {epoch_loss:.4f}")

    # ---- Entity-level dataset (trace) ----
    else:
        metadata = load_metadata(dataset_name)
        args.n_dim = metadata['node_feature_dim']
        args.e_dim = metadata['edge_feature_dim']

        model = build_model(args).to(device)
        optimizer = create_optimizer(args.optimizer, model, args.lr, args.weight_decay,
                                     skip_prob=args.skip_prob,
                                     unbiased=args.unbiased_correction)
        model.train()
        n_train = metadata['n_train']
        epoch_iter = tqdm(range(args.max_epoch))
        loss_history = []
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
                del g
            loss_history.append(epoch_loss)
            epoch_iter.set_description(f"Epoch {epoch} | train_loss: {epoch_loss:.4f}")

    # ---- Save results ----
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    result = {
        "exp_name": exp_name,
        "dataset": dataset_name,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_epoch": args.max_epoch,
        "skip_prob": getattr(args, 'skip_prob', None),
        "unbiased_correction": getattr(args, 'unbiased_correction', None),
        "seed": args.seed,
        "loss_history": loss_history,
        "final_loss": loss_history[-1] if loss_history else None,
    }

    result_path = os.path.join(args.save_dir, f"{exp_name}_results.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[Saved] Loss history -> {result_path}")

    ckpt_path = os.path.join(args.checkpoint_dir, f"{exp_name}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[Saved] Checkpoint   -> {ckpt_path}")
    print(f"\nFinal train loss: {loss_history[-1]:.4f}")

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    args = build_exp_args()
    run_training(args)
