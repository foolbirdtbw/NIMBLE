# 实验结果 Walkthrough

## 已完成的实验

### P0: Label-free Threshold Protocol ✅

**脚本**: [run_labelfree_threshold.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/run_labelfree_threshold.py)

3 个数据集 × 5 seeds × 4 threshold methods = 60 个实验点。

#### 结果汇总

| Dataset | Threshold | AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|
| **StreamSpot** | label-tuned | 98.89±1.38 | **98.43±0.41** | 96.90±0.79 | 100.00±0.00 | 3.20±0.84 |
| StreamSpot | benign-q0.95 | 98.72±2.64 | **98.21±0.96** | 97.50±2.17 | 99.00±2.24 | 5.20±4.60 |
| StreamSpot | benign-q0.975 | 98.72±2.64 | 78.38±43.82 | 78.82±44.07 | 78.00±43.67 | 2.40±2.61 |
| StreamSpot | benign-q0.99 | 98.72±2.64 | 77.87±43.54 | 78.79±44.06 | 77.00±43.10 | 2.40±2.61 |
| **Wget** | label-tuned | 87.07±4.13 | **82.66±3.68** | 87.84±5.34 | 78.40±6.07 | 11.20±5.93 |
| Wget | benign-q0.95 | 87.69±3.66 | 69.48±27.20 | 93.84±4.45 | 60.80±27.77 | 9.23±6.44 |
| Wget | benign-q0.975 | 87.69±3.66 | 67.58±29.94 | 93.72±4.60 | 59.20±29.31 | 9.23±6.44 |
| Wget | benign-q0.99 | 87.69±3.66 | 64.62±36.48 | 73.72±41.32 | 57.60±32.81 | 9.23±6.44 |
| **DARPA Trace** | label-tuned | 99.96±0.02 | **99.78±0.07** | 99.59±0.15 | 99.97±0.00 | 0.05±0.02 |
| Trace | benign-q0.95 | 99.96±0.02 | 63.81±2.76 | 46.90±3.00 | 100.00±0.00 | 12.59±1.47 |
| Trace | benign-q0.975 | 99.96±0.02 | 77.55±1.35 | 63.35±1.81 | 100.00±0.00 | 6.40±0.49 |
| Trace | benign-q0.99 | 99.96±0.02 | **89.09±0.75** | 80.33±1.21 | 100.00±0.00 | 2.71±0.21 |

> [!IMPORTANT]
> **关键发现**：
> - **StreamSpot**: benign-q0.95 几乎无损 (F1 98.21 vs label-tuned 98.43)，可以强有力地支持 label-free 部署
> - **DARPA Trace**: benign-q0.99 实现 F1 89.09%，recall 100%，FPR 2.71%——对于安全场景，100% recall + 可控 FPR 是合理的 trade-off
> - **Wget**: label-free 模式下 F1 下降显著 (69.48 vs 82.66)，benign validation 样本太少 (约12-13个) 导致分位数阈值不稳定

> [!WARNING]
> StreamSpot seed 4 在 q0.975/q0.99 出现了 F1=0 的退化情况（阈值过高，所有样本被预测为 benign），拉低了平均值。建议在论文中报告 median 而非 mean，或使用 q0.95 作为主推荐分位数。

---

### P1: Wget 5-seed Multi-seed Results ✅

从 label-free 实验的 label-tuned 行提取 Wget 主配置 5-seed 结果：

| Metric | Mean ± Std |
|---|---|
| AUC | 87.07 ± 4.13 |
| F1 | 82.66 ± 3.68 |
| Precision | 87.84 ± 5.34 |
| Recall | 78.40 ± 6.07 |
| FPR | 11.20 ± 5.93 |

> [!NOTE]
> Wget 5-seed F1 均值 82.66% 低于原始单次报告的 94.11%。这说明原始结果可能是 seed/split 偏好的结果。建议在论文中使用 5-seed 均值替代单次结果，并诚实说明变异。

---

### P1: Wget Bootstrap/CI vs MAGIC ✅

**脚本**: [run_bootstrap_ci.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/run_bootstrap_ci.py)

2000 bootstrap iterations per seed, 5 seeds aggregated:

| Metric | Mean | 95% CI |
|---|---|---|
| F1 | 84.80 | [72.73, 95.00] |
| FPR | 16.03 | [0.00, 64.71] |
| AUC | 87.17 | [72.41, 97.00] |
| **F1 − MAGIC F1** | **−9.08** | **[−21.15, +1.12]** |
| FPR − MAGIC FPR | +12.03 | [−4.00, +60.71] |

> [!CAUTION]
> **F1_minus_magic 的 95% CI 为 [−21.15, +1.12]，包含 0。**
> 这意味着 **无法声称 NIMBLE 在 Wget 上显著优于 MAGIC**。
> 论文中应诚实报告这一点，使用类似 "we do not observe a statistically significant improvement on Wget" 的措辞。

---

## 输出文件

| 文件 | 内容 |
|---|---|
| [labelfree_raw.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/labelfree_experiments/labelfree_raw.csv) | 60 行原始结果 |
| [labelfree_summary.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/labelfree_experiments/labelfree_summary.csv) | mean ± std 汇总 |
| [labelfree_table.tex](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/labelfree_experiments/labelfree_table.tex) | LaTeX 表格 |
| [bootstrap_ci_raw.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/labelfree_experiments/bootstrap_ci_raw.csv) | Bootstrap 原始数据 |
| [bootstrap_ci_summary.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/labelfree_experiments/bootstrap_ci_summary.csv) | CI 汇总 |

## 下一步
- [x] P2: Gaussian vs Mask DARPA 消融
- [x] P2: Edge Recon on/off 5-seed
- [x] P3: Artifact 整理

---

### P2: DARPA E3 Trace Corruption Ablation ✅

**脚本**: [run_p2_experiments.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/run_p2_experiments.py)

DARPA E3 Trace 上补做 Gaussian / Mask-token / No-corruption，5 training seeds。

| Corruption | AUC | F1 | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| **Gaussian** | 94.08 ± 2.74 | **79.35 ± 7.34** | 66.25 ± 9.87 | 100.00 ± 0.00 | **5.95 ± 2.74** |
| Mask-token | 91.98 ± 2.66 | 73.71 ± 6.44 | 58.79 ± 8.27 | 99.78 ± 0.48 | 8.03 ± 2.67 |
| No corruption | 92.97 ± 2.08 | 76.09 ± 5.17 | 61.63 ± 6.57 | 100.00 ± 0.00 | 7.06 ± 2.09 |

> [!IMPORTANT]
> **关键发现**：在 DARPA E3 Trace 上，Gaussian corruption 的五种子 mean F1 最高，FPR 也最低。这可以缓解 “Gaussian 只是 convenience” 的质疑。更稳妥的论文表述是：Gaussian 不是所有数据集/池化设定下的 universal optimum，但在 Trace 这种实体级 APT 场景中提供了更好的 F1/FPR trade-off。

---

### P2: Edge Reconstruction On/Off 5-seed ✅

3 个数据集 × 2 设置 × 5 seeds。

| Dataset | Edge reconstruction | AUC | F1 | Precision | Recall | FPR |
|---|---|---:|---:|---:|---:|---:|
| StreamSpot | with | 98.90 ± 1.39 | 98.52 ± 0.49 | 97.09 ± 0.94 | 100.00 ± 0.00 | 3.00 ± 1.00 |
| StreamSpot | without | 98.90 ± 1.39 | 98.52 ± 0.49 | 97.09 ± 0.94 | 100.00 ± 0.00 | 3.00 ± 1.00 |
| Wget | with | 86.62 ± 3.69 | 81.48 ± 3.22 | 89.92 ± 13.47 | 76.80 ± 10.73 | 12.00 ± 18.55 |
| Wget | without | 88.93 ± 3.40 | **84.96 ± 3.64** | 86.91 ± 10.84 | 84.80 ± 9.12 | 15.20 ± 16.59 |
| Trace | with | 94.08 ± 2.74 | 79.35 ± 7.34 | 66.25 ± 9.87 | 100.00 ± 0.00 | 5.95 ± 2.74 |
| Trace | without | 94.61 ± 1.66 | **80.49 ± 4.92** | 67.67 ± 6.88 | 99.78 ± 0.47 | 5.40 ± 1.64 |

> [!CAUTION]
> **关键发现**：Edge reconstruction 不是 universal win。StreamSpot 无差异；Wget 和 Trace 在 without-edge 下 F1 更高。建议在论文中把它降级为 auxiliary regularizer / optional structural objective，而不是核心必需组件。

---

### P3: Artifact 整理 ✅

新增内容已复制到：

| 目录 | 内容 |
|---|---|
| [p0_p1_label_free](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/NIMBLE_Resoponse_viewers/reproducibility_artifact/p0_p1_label_free) | label-free threshold、Wget multi-seed、bootstrap CI 脚本和输出 |
| [p2_experiments](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/NIMBLE_Resoponse_viewers/reproducibility_artifact/p2_experiments) | DARPA corruption、edge recon on/off 脚本、raw CSV、summary CSV、LaTeX tables |

核心输出文件：

| 文件 | 内容 |
|---|---|
| [p2_raw.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/p2_experiments/p2_raw.csv) | P2 全部 45 行 seed-level 原始结果 |
| [corruption_summary.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/p2_experiments/corruption_summary.csv) | DARPA corruption 汇总 |
| [edge_recon_summary.csv](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/p2_experiments/edge_recon_summary.csv) | Edge recon on/off 汇总 |
| [p2_tables.tex](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/p2_experiments/p2_tables.tex) | 可直接放入论文/补充材料的 LaTeX 表格 |
