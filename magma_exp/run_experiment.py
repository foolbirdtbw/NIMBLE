"""
magma_exp/run_experiment.py
===========================
Comparison experiment: Adam vs SkipUpdate on the NIMBLE GNN.

Runs both optimizers sequentially, collects loss curves, and produces a
side-by-side plot + summary table.

Usage (from project root):
    python magma_exp/run_experiment.py --dataset streamspot
    python magma_exp/run_experiment.py --dataset trace --max_epoch 10
    python magma_exp/run_experiment.py --dataset streamspot --n_runs 3
"""

import os
import sys
import json
import argparse
import numpy as np

# Ensure project root is on path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ---------------------------------------------------------------------------
# Argument parser for run_experiment (separate from train_exp)
# ---------------------------------------------------------------------------
def build_run_args():
    parser = argparse.ArgumentParser(description="Run Adam vs SkipUpdate comparison on GNN")
    parser.add_argument("--dataset", type=str, default="streamspot",
                        choices=["streamspot", "wget", "trace"])
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device id, -1 for CPU")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--negative_slope", type=float, default=0.2)
    parser.add_argument("--mask_rate", type=float, default=0.5)
    parser.add_argument("--alpha_l", type=float, default=3)
    parser.add_argument("--max_epoch", type=int, default=-1,
                        help="Max epochs (-1 = dataset default)")
    parser.add_argument("--skip_prob", type=float, default=0.5,
                        help="SkipUpdate block update probability")
    parser.add_argument("--n_runs", type=int, default=1,
                        help="Number of independent runs per optimizer (results averaged)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "results"),
                        help="Directory for results and plots")
    parser.add_argument("--checkpoint_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "checkpoints"))
    parser.add_argument("--no_plot", action="store_true",
                        help="Skip matplotlib plotting (useful on headless servers)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Run training for one optimizer config
# ---------------------------------------------------------------------------
def run_one(dataset, optimizer_name, base_args, seed, run_idx=0):
    """Run a single training session and return the result dict."""
    from magma_exp.train_exp import run_training

    class ArgsWrapper:
        pass

    args = ArgsWrapper()
    args.dataset = dataset
    args.device = base_args.device
    args.lr = base_args.lr
    args.weight_decay = base_args.weight_decay
    args.negative_slope = base_args.negative_slope
    args.mask_rate = base_args.mask_rate
    args.alpha_l = base_args.alpha_l
    args.loss_fn = "sce"
    args.pooling = "mean"
    args.optimizer = optimizer_name
    args.skip_prob = base_args.skip_prob
    args.unbiased_correction = True
    args.max_epoch = base_args.max_epoch
    args.seed = seed + run_idx
    args.save_dir = base_args.save_dir
    args.checkpoint_dir = base_args.checkpoint_dir
    args.exp_name = f"{dataset}_{optimizer_name}_seed{seed + run_idx}"

    return run_training(args)


# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------
def print_summary(results_by_opt):
    """Print a compact comparison table."""
    print("\n" + "=" * 70)
    print(f"{'OPTIMIZER':<18} {'RUNS':>5} {'INIT LOSS':>12} {'FINAL LOSS':>12} {'REDUCTION%':>12}")
    print("-" * 70)
    for opt_name, runs in results_by_opt.items():
        init_losses  = [r["loss_history"][0] for r in runs if r["loss_history"]]
        final_losses = [r["final_loss"]       for r in runs if r["final_loss"] is not None]
        if not final_losses:
            continue
        avg_init  = np.mean(init_losses)
        avg_final = np.mean(final_losses)
        reduction = (avg_init - avg_final) / avg_init * 100 if avg_init > 0 else 0
        print(f"{opt_name:<18} {len(runs):>5} {avg_init:>12.4f} {avg_final:>12.4f} {reduction:>11.1f}%")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Plot loss curves
# ---------------------------------------------------------------------------
def plot_curves(results_by_opt, dataset, save_dir, no_plot=False):
    """Plot & save loss curves comparison."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless-safe backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Warning] matplotlib not available, skipping plot.")
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"adam": "#2196F3", "adamw": "#FF9800", "skipupdate": "#E91E63"}
    linestyles = {"adam": "-", "adamw": "--", "skipupdate": "-"}

    for opt_name, runs in results_by_opt.items():
        if not runs:
            continue
        # Use average curve across runs
        max_len = max(len(r["loss_history"]) for r in runs)
        padded  = [r["loss_history"] + [None] * (max_len - len(r["loss_history"])) for r in runs]
        mean_curve = []
        for step in range(max_len):
            vals = [p[step] for p in padded if p[step] is not None]
            mean_curve.append(np.mean(vals) if vals else None)

        x = list(range(1, len(mean_curve) + 1))
        y = [v if v is not None else float("nan") for v in mean_curve]

        label = f"{opt_name}"
        if len(runs) > 1:
            label += f" (avg {len(runs)} runs)"

        ax.plot(x, y,
                label=label,
                color=colors.get(opt_name, "gray"),
                linestyle=linestyles.get(opt_name, "-"),
                linewidth=2.0, marker="o", markersize=3)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Train Loss", fontsize=12)
    ax.set_title(f"Adam vs SkipUpdate on {dataset.capitalize()} GNN\n"
                 f"(SkipUpdate: p=0.5, scale=2, dense momentum)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{dataset}_loss_comparison.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[Saved] Loss comparison plot -> {out_path}")
    if not no_plot:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    base_args = build_run_args()
    optimizers = ["adam", "skipupdate"]

    print("\n" + "#" * 70)
    print(f"  SkipUpdate vs Adam Comparison Experiment")
    print(f"  Dataset : {base_args.dataset}")
    print(f"  Runs    : {base_args.n_runs} per optimizer")
    print(f"  LR      : {base_args.lr}")
    print(f"  Device  : {'CPU' if base_args.device < 0 else f'cuda:{base_args.device}'}")
    print("#" * 70)

    results_by_opt = {}
    all_results = []

    for opt_name in optimizers:
        print(f"\n{'─'*50}")
        print(f"  Running optimizer: {opt_name.upper()}")
        print(f"{'─'*50}")
        runs = []
        for run_idx in range(base_args.n_runs):
            if base_args.n_runs > 1:
                print(f"\n  [Run {run_idx+1}/{base_args.n_runs}]")
            result = run_one(base_args.dataset, opt_name, base_args,
                             seed=base_args.seed, run_idx=run_idx)
            runs.append(result)
            all_results.append(result)
        results_by_opt[opt_name] = runs

    # Save combined results
    os.makedirs(base_args.save_dir, exist_ok=True)
    combined_path = os.path.join(
        base_args.save_dir,
        f"{base_args.dataset}_comparison_results.json"
    )
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Saved] Combined results -> {combined_path}")

    # Print summary
    print_summary(results_by_opt)

    # Plot
    if not base_args.no_plot:
        plot_curves(results_by_opt, base_args.dataset, base_args.save_dir, no_plot=False)
    else:
        plot_curves(results_by_opt, base_args.dataset, base_args.save_dir, no_plot=True)

    print("\nExperiment complete!")


if __name__ == '__main__':
    main()
