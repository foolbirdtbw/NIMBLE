from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "tc_bqts_precision_summary_final"
OUT_DIR.mkdir(exist_ok=True)


RAW_FILES = [
    ROOT / "tc_bqts_precision_theia_fine" / "tc_bqts_precision_raw.csv",
    *[
        ROOT / f"tc_bqts_precision_theia_seed{seed}" / "tc_bqts_precision_raw.csv"
        for seed in range(1, 5)
    ],
    ROOT / "tc_bqts_precision_sweep" / "tc_bqts_precision_raw.csv",
    *[
        ROOT / f"tc_bqts_precision_cadets_seed{seed}" / "tc_bqts_precision_raw.csv"
        for seed in range(1, 5)
    ],
    ROOT / "tc_bqts_precision_cadets_seed2_refined" / "tc_bqts_precision_raw.csv",
    ROOT / "tc_bqts_precision_cadets_seed2_fine" / "tc_bqts_precision_raw.csv",
]


def load_raw() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in RAW_FILES:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["source"] = path.parent.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No TC BQTS raw files found.")
    return pd.concat(frames, ignore_index=True)


def summarize(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metrics = ["precision", "recall", "f1", "fpr"]
    grouped = frame.groupby(group_cols, dropna=False)[metrics]
    out = grouped.agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in out.columns
    ]
    out["runs"] = frame.groupby(group_cols, dropna=False).size().to_numpy()
    return out.sort_values(["dataset", "f1_mean"], ascending=[True, False])


def main() -> None:
    raw = load_raw()
    raw.to_csv(OUT_DIR / "tc_bqts_all_raw.csv", index=False)

    # Theia: report the fixed, preselected BQTS setting across five training
    # seeds and five detector seeds. This is the most defensible manuscript row.
    theia_fixed = raw[
        (raw["dataset"] == "theia")
        & (raw["n_estimators"] == 500)
        & (raw["max_samples"].astype(str) == "1.0")
        & (raw["threshold_method"].isin(["benign-q0.9955", "label-tuned upper bound"]))
        & (raw["train_seed"].isin([0, 1, 2, 3, 4]))
    ].copy()
    theia_fixed = theia_fixed.drop_duplicates(
        ["dataset", "train_seed", "seed", "n_estimators", "max_samples", "threshold_method"]
    )
    summarize(
        theia_fixed,
        ["dataset", "threshold_method", "n_estimators", "max_samples"],
    ).to_csv(OUT_DIR / "theia_fixed_5train_5detector_summary.csv", index=False)

    # CADETS: keep the best fine-tuned diagnostic setting, but make its limited
    # train-seed scope explicit in the output.
    cadets_fine = raw[
        (raw["dataset"] == "cadets")
        & (raw["source"] == "tc_bqts_precision_cadets_seed2_fine")
        & (raw["n_estimators"].isin([1000, 1500]))
        & (raw["max_samples"].astype(str) == "1.0")
    ].copy()
    summarize(
        cadets_fine,
        ["dataset", "train_seed", "threshold_method", "n_estimators", "max_samples"],
    ).to_csv(OUT_DIR / "cadets_seed2_fine_summary.csv", index=False)

    combined_rows = []
    for label, path in [
        ("theia_fixed_5train_5detector", OUT_DIR / "theia_fixed_5train_5detector_summary.csv"),
        ("cadets_seed2_fine", OUT_DIR / "cadets_seed2_fine_summary.csv"),
    ]:
        df = pd.read_csv(path)
        df.insert(0, "report_scope", label)
        combined_rows.append(df)
    combined = pd.concat(combined_rows, ignore_index=True)
    combined.to_csv(OUT_DIR / "tc_bqts_report_candidates.csv", index=False)

    display_cols = [
        "report_scope",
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
        "runs",
    ]
    table = combined[display_cols].copy()
    for col in [
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "fpr_mean",
        "fpr_std",
    ]:
        table[col] = table[col] * 100
    table.to_latex(
        OUT_DIR / "tc_bqts_report_candidates.tex",
        index=False,
        float_format="%.2f",
        escape=False,
    )
    print(table.sort_values(["dataset", "f1_mean"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
