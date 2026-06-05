"""
Label-free BQTS precision sweep for DARPA TC entity-level datasets.

Supported datasets: trace, theia, cadets.

The script can either load cached embeddings or extract them from an existing
NIMBLE checkpoint. Thresholds are selected only from held-out benign training
scores. Attack labels are used only after the threshold is frozen, for reporting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from model.autoencoder_graphsage_denosing import build_model
from utils.utils import create_optimizer, set_random_seed
from utils.loaddata import load_entity_level_dataset, load_metadata


def make_args(dataset: str, n_dim: int, e_dim: int, **kw):
    args = SimpleNamespace()
    args.dataset = dataset
    args.device = kw.pop("device", 0)
    args.lr = kw.pop("lr", 0.001)
    args.weight_decay = kw.pop("weight_decay", 5e-4)
    args.negative_slope = kw.pop("negative_slope", 0.2)
    args.mask_rate = kw.pop("mask_rate", 0.5)
    args.alpha_l = kw.pop("alpha_l", 3)
    args.optimizer = kw.pop("optimizer", "adam")
    args.loss_fn = kw.pop("loss_fn", "sce")
    args.pooling = kw.pop("pooling", "mean")
    args.eval_method = kw.pop("eval_method", "iforest")
    args.n_dim = n_dim
    args.e_dim = e_dim
    args.num_hidden = kw.pop("num_hidden", 64)
    args.num_layers = kw.pop("num_layers", 3)
    args.max_epoch = kw.pop("max_epoch", 50)
    args.lambda_weight = kw.pop("lambda_weight", 0.5)
    args.noise_std = kw.pop("noise_std", 0.1)
    args.bounded_noise = kw.pop("bounded_noise", False)
    args.renorm_noise = kw.pop("renorm_noise", False)
    args.aggregator = kw.pop("aggregator", "mean")
    for key, value in kw.items():
        setattr(args, key, value)
    return args


def train_model(dataset: str, checkpoint: Path, device: torch.device, seed: int, max_epoch: int):
    metadata = load_metadata(dataset)
    args = make_args(
        dataset,
        metadata["node_feature_dim"],
        metadata["edge_feature_dim"],
        device=device.index if device.type == "cuda" and device.index is not None else 0,
        max_epoch=max_epoch,
    )
    model = build_model(args).to(device)

    set_random_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    optimizer = create_optimizer("adam", model, args.lr, args.weight_decay)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for _ in tqdm(range(max_epoch), desc=f"{dataset} seed {seed} train"):
        for i in range(metadata["n_train"]):
            g = load_entity_level_dataset(dataset, "train", i).to(device)
            loss = model(g) / metadata["n_train"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            del g, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    torch.save(model.state_dict(), checkpoint)
    model.eval()
    return model, metadata


def load_or_train_model(
    dataset: str,
    checkpoint: Path,
    device: torch.device,
    seed: int,
    max_epoch: int,
    force_train: bool,
):
    metadata = load_metadata(dataset)
    args = make_args(
        dataset,
        metadata["node_feature_dim"],
        metadata["edge_feature_dim"],
        device=device.index if device.type == "cuda" and device.index is not None else 0,
        max_epoch=max_epoch,
    )
    model = build_model(args).to(device)
    if checkpoint.exists() and not force_train:
        try:
            state = torch.load(checkpoint, map_location=device)
            model.load_state_dict(state)
            model.eval()
            return model, metadata
        except RuntimeError as exc:
            print(f"Checkpoint {checkpoint} is incompatible with current model; retraining. ({exc})")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return train_model(dataset, checkpoint, device, seed, max_epoch)


def extract_embeddings(dataset: str, model, metadata: dict, device: torch.device):
    malicious, _ = metadata["malicious"]
    n_train, n_test = metadata["n_train"], metadata["n_test"]

    train_parts = []
    with torch.no_grad():
        for i in range(n_train):
            print(f"  embedding {dataset} train {i + 1}/{n_train}")
            g = load_entity_level_dataset(dataset, "train", i).to(device)
            train_parts.append(np.nan_to_num(model.embed(g).detach().cpu().numpy()))
            del g
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        x_train = np.concatenate(train_parts, axis=0)

        skip_benign = 0
        test_parts = []
        for i in range(n_test):
            print(f"  embedding {dataset} test {i + 1}/{n_test}")
            g = load_entity_level_dataset(dataset, "test", i).to(device)
            if i != n_test - 1:
                skip_benign += g.number_of_nodes()
            test_parts.append(np.nan_to_num(model.embed(g).detach().cpu().numpy()))
            del g
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        x_test_all = np.concatenate(test_parts, axis=0)

    y_all = np.zeros(x_test_all.shape[0], dtype=np.int8)
    y_all[np.asarray(malicious, dtype=np.int64)] = 1
    test_idx = np.array([i for i in range(x_test_all.shape[0]) if i >= skip_benign or y_all[i] == 1])
    return x_train, x_test_all[test_idx], y_all[test_idx]


def metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(np.int8)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    return dict(
        auc=auc,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def label_tuned_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1))
    threshold = thresholds[min(best, len(thresholds) - 1)]
    out = metrics_at_threshold(y_true, scores, float(threshold))
    out["threshold_method"] = "label-tuned upper bound"
    out["quantile"] = np.nan
    return out


def parse_values(text: str, cast=float):
    out = []
    for item in text.split(","):
        item = item.strip()
        if item:
            out.append(cast(item))
    return out


def evaluate_dataset(
    dataset: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    n_estimators: int,
    max_samples,
    quantiles: list[float],
    val_size: int,
    fit_size: int | None,
) -> list[dict]:
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    rng = np.random.default_rng(seed)
    n_val = min(val_size, max(1, x_train_s.shape[0] // 3))
    val_idx = rng.choice(x_train_s.shape[0], n_val, replace=False)
    train_mask = np.ones(x_train_s.shape[0], dtype=bool)
    train_mask[val_idx] = False
    fit_pool = np.flatnonzero(train_mask)
    if fit_size is not None and fit_size < fit_pool.size:
        fit_idx = rng.choice(fit_pool, fit_size, replace=False)
    else:
        fit_idx = fit_pool

    clf = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        max_samples=max_samples,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(x_train_s[fit_idx])

    val_scores = -clf.decision_function(x_train_s[val_idx])
    test_scores = -clf.decision_function(x_test_s)

    rows = [label_tuned_metrics(y_test, test_scores)]
    for q in quantiles:
        threshold = float(np.quantile(val_scores, q))
        row = metrics_at_threshold(y_test, test_scores, threshold)
        row["threshold_method"] = f"benign-q{q:g}"
        row["quantile"] = q
        rows.append(row)

    for row in rows:
        row.update(
            dataset=dataset,
            train_seed=None,
            seed=seed,
            n_estimators=n_estimators,
            max_samples=str(max_samples),
            val_size=n_val,
            fit_size=len(fit_idx),
            test_n=len(y_test),
            test_attacks=int(y_test.sum()),
        )
    return rows


def summarize(raw: pd.DataFrame, out_dir: Path):
    metrics = ["auc", "precision", "recall", "f1", "fpr", "tp", "fp", "tn", "fn"]
    group_cols = ["dataset", "threshold_method", "n_estimators", "max_samples"]
    summary = raw.groupby(group_cols)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(col).rstrip("_") for col in summary.columns]
    summary = summary.sort_values(
        ["dataset", "f1_mean", "precision_mean", "recall_mean"],
        ascending=[True, False, False, False],
    )
    summary.to_csv(out_dir / "tc_bqts_precision_summary.csv", index=False)

    table_rows = []
    for _, row in summary.iterrows():
        table_rows.append(
            {
                "Dataset": row["dataset"],
                "Threshold": row["threshold_method"],
                "iForest": f"{int(row['n_estimators'])}, max_samples={row['max_samples']}",
                "AUC": f"{row['auc_mean']*100:.2f} $\\pm$ {row['auc_std']*100:.2f}",
                "Precision": f"{row['precision_mean']*100:.2f} $\\pm$ {row['precision_std']*100:.2f}",
                "Recall": f"{row['recall_mean']*100:.2f} $\\pm$ {row['recall_std']*100:.2f}",
                "F1": f"{row['f1_mean']*100:.2f} $\\pm$ {row['f1_std']*100:.2f}",
                "FPR": f"{row['fpr_mean']*100:.2f} $\\pm$ {row['fpr_std']*100:.2f}",
            }
        )
    pd.DataFrame(table_rows).to_latex(out_dir / "tc_bqts_precision_table.tex", index=False, escape=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="theia,cadets")
    parser.add_argument("--checkpoint-dir", default="tc_bqts_precision_sweep/checkpoints")
    parser.add_argument("--cache-dir", default="tc_bqts_precision_sweep/embedding_cache")
    parser.add_argument("--out-dir", default="tc_bqts_precision_sweep")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n-estimators", default="200,500")
    parser.add_argument("--max-samples", default="1.0,0.5,auto")
    parser.add_argument("--quantiles", default="0.95,0.975,0.99,0.995,0.9975,0.999")
    parser.add_argument("--val-size", type=int, default=100000)
    parser.add_argument("--fit-size", type=int, default=500000)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--force-embed", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--max-epoch", type=int, default=50)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tc_bqts_precision_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = parse_values(args.seeds, int)
    n_estimators_values = parse_values(args.n_estimators, int)
    max_samples_values = ["auto" if x.strip() == "auto" else float(x.strip()) for x in args.max_samples.split(",")]
    quantiles = parse_values(args.quantiles, float)
    fit_size = None if args.fit_size <= 0 else args.fit_size
    device = torch.device(f"cuda:{args.device}" if args.device >= 0 and torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    raw_path = out_dir / "tc_bqts_precision_raw.csv"
    rows = []
    done = set()
    if raw_path.exists():
        old = pd.read_csv(raw_path)
        rows = old.to_dict("records")
        done = {
            (r["dataset"], int(r["seed"]), int(r["n_estimators"]), str(r["max_samples"]))
            for r in rows
        }
        print(f"Resuming from {raw_path}: {len(rows)} rows")

    for dataset in datasets:
        emb_path = cache_dir / f"{dataset}_trainseed{args.train_seed}_original_embeddings.npz"
        if emb_path.exists() and not args.force_embed:
            print(f"Loading cached embeddings: {emb_path}")
            emb = np.load(emb_path)
            x_train, x_test, y_test = emb["x_train"], emb["x_test"], emb["y_test"]
        else:
            checkpoint = Path(args.checkpoint_dir) / f"checkpoint-{dataset}-seed{args.train_seed}.pt"
            print(f"Extracting embeddings for {dataset} from {checkpoint}")
            model, metadata = load_or_train_model(
                dataset,
                checkpoint,
                device,
                args.train_seed,
                args.max_epoch,
                args.force_train,
            )
            x_train, x_test, y_test = extract_embeddings(dataset, model, metadata, device)
            np.savez_compressed(emb_path, x_train=x_train, x_test=x_test, y_test=y_test)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            f"{dataset}: x_train={x_train.shape}, x_test={x_test.shape}, "
            f"attacks={int(y_test.sum())}, benign={int((y_test == 0).sum())}"
        )
        for seed in seeds:
            for n_estimators in n_estimators_values:
                for max_samples in max_samples_values:
                    key = (dataset, seed, n_estimators, str(max_samples))
                    if key in done:
                        print(f"[skip] {key}")
                        continue
                    print(f"[run] dataset={dataset} seed={seed} n={n_estimators} max_samples={max_samples}")
                    setting_rows = evaluate_dataset(
                        dataset,
                        x_train,
                        x_test,
                        y_test,
                        seed,
                        n_estimators,
                        max_samples,
                        quantiles,
                        args.val_size,
                        fit_size,
                    )
                    for row in setting_rows:
                        row["train_seed"] = args.train_seed
                    rows.extend(setting_rows)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(f"  saved {len(rows)} rows")

    raw = pd.DataFrame(rows)
    raw.to_csv(raw_path, index=False)
    summary = summarize(raw, out_dir)
    cols = [
        "dataset",
        "threshold_method",
        "n_estimators",
        "max_samples",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "fpr_mean",
        "fpr_std",
    ]
    print("\nTop settings per dataset by F1:")
    for dataset in datasets:
        print(f"\n### {dataset}")
        print(summary[summary["dataset"] == dataset][cols].head(15).to_string(index=False))
    print(f"\nDone: {out_dir}")


if __name__ == "__main__":
    main()
