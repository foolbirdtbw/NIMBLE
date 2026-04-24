"""
Config for magma_exp experiments.
Extends the original project's args without modifying the original config.py.
"""
import argparse
import sys
import os

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_exp_args():
    """Build argument parser for magma_exp experiments."""
    parser = argparse.ArgumentParser(description="MAGMA/SkipUpdate Experiment on GNN")

    # ---- Dataset / Model (mirrors original config) ----
    parser.add_argument("--dataset", type=str, default="streamspot",
                        choices=["streamspot", "wget", "trace"],
                        help="Dataset to train on")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device id, -1 for CPU")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="Weight decay (L2 penalty)")
    parser.add_argument("--negative_slope", type=float, default=0.2,
                        help="Negative slope of leaky relu for GAT")
    parser.add_argument("--mask_rate", type=float, default=0.5,
                        help="Graph node masking rate for GMAE")
    parser.add_argument("--alpha_l", type=float, default=3,
                        help="Power index for SCE loss")
    parser.add_argument("--loss_fn", type=str, default="sce")
    parser.add_argument("--pooling", type=str, default="mean")

    # ---- Optimizer selection ----
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "adamw", "skipupdate"],
                        help="Optimizer: adam | adamw | skipupdate (SkipUpdate from Magma paper)")
    parser.add_argument("--skip_prob", type=float, default=0.5,
                        help="For SkipUpdate: probability a block IS updated (default 0.5 -> 50%% skipped)")
    parser.add_argument("--unbiased_correction", action="store_true", default=True,
                        help="Apply scale=1/p unbiased correction in SkipUpdate")

    # ---- Epoch override (dataset defaults set in train_exp.py) ----
    parser.add_argument("--max_epoch", type=int, default=-1,
                        help="Override max epoch (-1 = use dataset default)")

    # ---- Experiment tracking ----
    parser.add_argument("--exp_name", type=str, default="",
                        help="Experiment name prefix for saved files (default: auto-generated)")
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "results"),
                        help="Directory to save results and loss curves")
    parser.add_argument("--checkpoint_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "checkpoints"),
                        help="Directory to save model checkpoints")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()
    return args
