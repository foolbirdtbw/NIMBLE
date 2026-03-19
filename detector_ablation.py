"""
检测器消融实验：iForest vs LOF vs One-Class SVM
==================================================
对比对象: IsolationForest（基线）、LOF（局部异常因子）、One-Class SVM（轻量版）
评价指标: F1-Score、FPR、推理时间（秒）、峰值内存（MB）、AUC-ROC
数据集  : DARPA E3 Trace（entity-level，复用已有 checkpoint-trace.pt）

运行方式：
    cd c:/CODE/WORKSPACE/PYTHON/NIMBLE
    python detector_ablation.py

输出：
    - 控制台打印对比表格
    - detector_ablation_results/detector_comparison_trace_<timestamp>.csv
"""

import os
import time
import tracemalloc
import warnings
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# Scikit-learn detectors
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
)

# Project modules
from utils.config import build_args
from utils.loaddata import load_entity_level_dataset, load_metadata
from utils.utils import set_random_seed
from model.autoencoder_graphsage_denosing import build_model

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
DATASET = "trace"
CHECKPOINT_PATH = "./checkpoints/checkpoint-trace.pt"
OUTPUT_DIR = "./detector_ablation_results"
RANDOM_SEED = 0

# 检测器拟合最大训练样本数（避免在 2.6M 节点上直接拟合导致 OOM/超时）
# 标准做法：用代表性子集拟合，测试集仍使用全量
MAX_TRAIN_SAMPLES = 50_000

# 检测器定义（轻量，与研究设计对齐）
DETECTOR_CONFIGS = {
    "iForest": IsolationForest(
        n_estimators=100, contamination="auto", random_state=RANDOM_SEED
    ),
    "LOF": LocalOutlierFactor(
        n_neighbors=20, contamination="auto", novelty=True
    ),
    "OneClassSVM": OneClassSVM(nu=0.1, kernel="rbf", gamma="auto"),
}


# ---------------------------------------------------------------------------
# 嵌入提取
# ---------------------------------------------------------------------------
def extract_embeddings(model, metadata, device):
    """
    提取 trace 数据集的训练集和测试集节点嵌入。
    与 diy_eval._evaluate_entity_level 逻辑一致。
    """
    malicious, _ = metadata["malicious"]
    n_train = metadata["n_train"]
    n_test = metadata["n_test"]

    model.eval()
    with torch.no_grad():
        # 训练集嵌入（全部良性）
        x_train_list = []
        print(f"  提取训练集嵌入 ({n_train} 个图)...")
        for i in range(n_train):
            g = load_entity_level_dataset(DATASET, "train", i).to(device)
            emb = model.embed(g).cpu().numpy()
            emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
            x_train_list.append(emb)
            del g
        x_train = np.concatenate(x_train_list, axis=0)

        # 测试集嵌入（良性 + 恶意）
        skip_benign = 0
        x_test_list = []
        print(f"  提取测试集嵌入 ({n_test} 个图)...")
        for i in range(n_test):
            g = load_entity_level_dataset(DATASET, "test", i).to(device)
            if i != n_test - 1:
                skip_benign += g.number_of_nodes()
            emb = model.embed(g).cpu().numpy()
            emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
            x_test_list.append(emb)
            del g
        x_test_all = np.concatenate(x_test_list, axis=0)

        # 构建测试标签
        n = x_test_all.shape[0]
        y_test_all = np.zeros(n)
        y_test_all[malicious] = 1.0

        # 排除训练样本（与 eval.py 保持一致）
        test_idx = [
            i for i in range(n)
            if i >= skip_benign or y_test_all[i] == 1.0
        ]
        x_test = x_test_all[test_idx]
        y_test = y_test_all[test_idx]

    print(f"  训练集形状: {x_train.shape}")
    print(f"  测试集形状: {x_test.shape}  (恶意节点: {int(y_test.sum())})")
    return x_train, x_test, y_test


# ---------------------------------------------------------------------------
# 单个检测器评估
# ---------------------------------------------------------------------------
def evaluate_detector(name, detector, x_train_scaled, x_train_fit, x_test_scaled, y_test):
    """
    对单个检测器进行拟合、推理，并计算各项指标。

    Args:
        x_train_scaled: 全量训练集（用于 Z-score 参考，不直接传入 fit）
        x_train_fit:    用于 detector.fit() 的子集（≤ MAX_TRAIN_SAMPLES）
        x_test_scaled:  全量测试集（用于推理）
        y_test:         测试集标签

    Returns:
        dict: 包含 fit_time, infer_time, peak_mem_mb, auc, f1, fpr
    """
    # --- 拟合（使用子集，避免超大数据集超时） ---
    t0 = time.perf_counter()
    detector.fit(x_train_fit)
    fit_time = time.perf_counter() - t0

    # --- 推理 + 内存计量 ---
    tracemalloc.start()
    t1 = time.perf_counter()
    scores = -detector.decision_function(x_test_scaled)  # 越大越异常
    infer_time = time.perf_counter() - t1
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mem_mb = peak_bytes / (1024 ** 2)

    # --- 性能指标 ---
    auc = roc_auc_score(y_test, scores)

    # 最优 F1 阈值
    precision, recall, thresholds = precision_recall_curve(y_test, scores)
    f1_arr = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = int(np.argmax(f1_arr))
    best_thres = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
    best_f1 = float(f1_arr[best_idx])

    # FPR at best threshold
    y_pred = (scores >= best_thres).astype(int)
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())
    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    return {
        "detector": name,
        "auc": round(auc, 6),
        "f1": round(best_f1, 6),
        "precision": round(precision_val, 6),
        "recall": round(recall_val, 6),
        "fpr": round(fpr, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fit_time_s": round(fit_time, 4),
        "infer_time_s": round(infer_time, 4),
        "total_time_s": round(fit_time + infer_time, 4),
        "peak_mem_mb": round(peak_mem_mb, 4),
    }


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    set_random_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── 1. 加载模型 ──────────────────────────────────────────────────────────
    print("=" * 60)
    print("检测器消融实验 | 数据集: DARPA E3 Trace")
    print("=" * 60)

    device = torch.device("cpu")  # trace 评估用 cpu 即可

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint 不存在: {CHECKPOINT_PATH}\n"
            "请先运行 train.py 训练 trace 模型。"
        )

    # ── 从 checkpoint 自动推断模型架构 ──────────────────────────────────────
    state = torch.load(CHECKPOINT_PATH, map_location=device)

    # 通过 encoder.layers.N.fc_self.weight 的最大 N 推断 num_layers
    import re as _re
    layer_indices = [
        int(m.group(1))
        for k in state.keys()
        for m in [_re.search(r"encoder\.layers\.(\d+)\.", k)]
        if m
    ]
    detected_layers = max(layer_indices) + 1 if layer_indices else 3

    # 通过 fc_self.weight 的输出维度推断 num_hidden
    hidden_key = next(
        (k for k in state.keys() if "fc_self.weight" in k), None
    )
    detected_hidden = state[hidden_key].shape[0] if hidden_key else 64

    print(f"\n  [自动检测] num_layers={detected_layers}, num_hidden={detected_hidden}")

    args = build_args()
    args.dataset = DATASET
    args.num_hidden = detected_hidden
    args.num_layers = detected_layers

    metadata = load_metadata(DATASET)
    args.n_dim = metadata["node_feature_dim"]
    args.e_dim = metadata["edge_feature_dim"]

    model = build_model(args)

    # 手动过滤形状不匹配的 key（PyTorch strict=False 仍会对尺寸不符报错）
    # edge_recon_fc / encoder_to_decoder 仅用于训练损失，embed() 不涉及，可安全跳过
    model_state = model.state_dict()
    filtered_state = {}
    skipped = []
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered_state[k] = v
        else:
            skipped.append(k)
    if skipped:
        print(f"  [信息] 跳过形状不匹配的训练层（推理不需要）: {skipped}")
    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    model = model.to(device)
    print(f"✓ 已加载模型: {CHECKPOINT_PATH}")

    # ── 2. 提取嵌入 ──────────────────────────────────────────────────────────
    print("\n[步骤 1/3] 提取节点嵌入...")
    x_train, x_test, y_test = extract_embeddings(model, metadata, device)

    # 标准化（对所有检测器统一 Z-score，使用全量训练集统计量）
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # 子采样训练集用于 detector.fit()（代表性采样，避免 2.6M 超时/OOM）
    n_train_total = x_train_scaled.shape[0]
    if n_train_total > MAX_TRAIN_SAMPLES:
        rng = np.random.default_rng(RANDOM_SEED)
        sub_idx = rng.choice(n_train_total, MAX_TRAIN_SAMPLES, replace=False)
        x_train_fit = x_train_scaled[sub_idx]
        print(f"✓ 嵌入提取完成，已完成 Z-score 标准化")
        print(f"  [子采样] 从 {n_train_total:,} 训练节点中随机选取 {MAX_TRAIN_SAMPLES:,} 用于检测器拟合")
    else:
        x_train_fit = x_train_scaled
        print(f"✓ 嵌入提取完成，已完成 Z-score 标准化")

    # ── 3. 逐检测器评估 ───────────────────────────────────────────────────────
    print("\n[步骤 2/3] 运行三个检测器...")
    results = []
    for name, detector in DETECTOR_CONFIGS.items():
        print(f"\n  → {name} ...")
        result = evaluate_detector(
            name, detector, x_train_scaled, x_train_fit, x_test_scaled, y_test
        )
        results.append(result)
        print(
            f"     AUC={result['auc']:.4f}  F1={result['f1']:.4f}  "
            f"FPR={result['fpr']:.4f}  "
            f"推理时间={result['infer_time_s']:.4f}s  "
            f"峰值内存={result['peak_mem_mb']:.2f}MB"
        )

    # ── 4. 打印汇总表格 ───────────────────────────────────────────────────────
    print("\n[步骤 3/3] 结果汇总")
    print("=" * 90)
    header = (
        f"{'检测器':<14} {'AUC':>8} {'F1':>8} {'FPR':>8} "
        f"{'推理时间(s)':>12} {'峰值内存(MB)':>14} {'TP':>6} {'FP':>6} {'TN':>8} {'FN':>6}"
    )
    print(header)
    print("-" * 90)
    for r in results:
        print(
            f"{r['detector']:<14} "
            f"{r['auc']:>8.4f} "
            f"{r['f1']:>8.4f} "
            f"{r['fpr']:>8.4f} "
            f"{r['infer_time_s']:>12.4f} "
            f"{r['peak_mem_mb']:>14.2f} "
            f"{r['tp']:>6} "
            f"{r['fp']:>6} "
            f"{r['tn']:>8} "
            f"{r['fn']:>6}"
        )
    print("=" * 90)

    # ── 5. 保存 CSV ───────────────────────────────────────────────────────────
    import csv

    csv_path = os.path.join(
        OUTPUT_DIR, f"detector_comparison_trace_{timestamp}.csv"
    )
    fieldnames = [
        "detector", "auc", "f1", "precision", "recall", "fpr",
        "tp", "fp", "tn", "fn",
        "fit_time_s", "infer_time_s", "total_time_s", "peak_mem_mb",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✓ 结果已保存至: {csv_path}")

    # ── 6. 打印效率排名 ────────────────────────────────────────────────────────
    print("\n── 效率排名（推理时间 ascending）──")
    sorted_by_time = sorted(results, key=lambda r: r["infer_time_s"])
    for rank, r in enumerate(sorted_by_time, 1):
        print(
            f"  #{rank} {r['detector']:<14}  "
            f"推理={r['infer_time_s']:.4f}s  内存={r['peak_mem_mb']:.2f}MB  F1={r['f1']:.4f}"
        )

    print("\n── 性能排名（F1 descending）──")
    sorted_by_f1 = sorted(results, key=lambda r: r["f1"], reverse=True)
    for rank, r in enumerate(sorted_by_f1, 1):
        print(
            f"  #{rank} {r['detector']:<14}  "
            f"F1={r['f1']:.4f}  FPR={r['fpr']:.4f}  AUC={r['auc']:.4f}"
        )

    print("\n实验完成！")
    return results


if __name__ == "__main__":
    main()
