# magma_exp — SkipUpdate Optimizer Experiment for GNN

实验目的：验证论文 [*On Surprising Effectiveness of Masking Updates in Adaptive Optimizers*](https://arxiv.org/abs/2407.xxxxx)（Google + Northwestern University）中提出的 **SkipUpdate** 优化器策略是否对图神经网络（GNN）有效。

> 所有代码位于 `magma_exp/`，**不修改原始代码**。

---

## 核心原理

### SkipUpdate 算法

对每个参数块 $b$，每步更新时：

| 步骤 | 说明 |
|------|------|
| 1. **保存旧参数** | $\theta_{old}^{(b)} \leftarrow \theta_t^{(b)}$ |
| 2. **Adam 完整步** | 动量（$m_t, v_t$）**始终**密集更新，同时计算 $\Delta_t^{(b)}$ |
| 3. **随机掩码** | 采样 $m_t^{(b)} \sim \mathrm{Bernoulli}(p=0.5)$ |
| 4. **参数更新** | $m=1$：$\theta_{t+1}^{(b)} = \theta_{old} + s \cdot \Delta_t^{(b)}$，$s = 1/p = 2$；$m=0$：恢复 $\theta_{old}$ |

**关键性质：**
- **动量保持**：即使参数不更新，动量估计仍密集更新（与 SkipAdam 区别）
- **无偏校正**：$s = 1/p = 2$ 确保期望更新量与标准 Adam 一致
- **曲率正则化**（Proposition 1）：引入隐式正则化项 $\sum_b \frac{1-p}{2p} (\Delta_t^{(b)})^\top H_{bb} \Delta_t^{(b)}$，引导优化至更平坦极小值

---

## 文件结构

```
magma_exp/
├── __init__.py
├── skip_update.py      # SkipUpdateAdam 优化器实现
├── config.py           # 实验参数配置
├── train_exp.py        # 单次训练脚本（adam / skipupdate）
├── run_experiment.py   # 对比实验入口（自动运行两种优化器并绘图）
├── results/            # 自动生成：loss JSON + 对比图 PNG
└── checkpoints/        # 自动生成：模型权重
```

---

## 快速开始

**需在项目根目录（`c:\CODE\WORKSPACE\PYTHON\NIMBLE`）运行所有命令。**

### 1. 冒烟测试（验证优化器实现正确性）

```bash
python magma_exp/skip_update.py
```

### 2. 单次训练（选择优化器）

```bash
# 使用标准 Adam
python magma_exp/train_exp.py --dataset streamspot --optimizer adam

# 使用 SkipUpdate（50% 跳过 + 2x 无偏缩放）
python magma_exp/train_exp.py --dataset streamspot --optimizer skipupdate

# 在 trace 数据集上运行（指定 epoch 数）
python magma_exp/train_exp.py --dataset trace --optimizer skipupdate --max_epoch 10
```

### 3. 对比实验（推荐）

```bash
# streamspot 数据集：Adam vs SkipUpdate
python magma_exp/run_experiment.py --dataset streamspot

# 多次重复取平均（提升稳定性）
python magma_exp/run_experiment.py --dataset streamspot --n_runs 3

# 不显示图形（服务器环境）
python magma_exp/run_experiment.py --dataset streamspot --no_plot
```

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | `streamspot` | 数据集：`streamspot` / `wget` / `trace` |
| `--optimizer` | `adam` | 优化器：`adam` / `skipupdate` |
| `--skip_prob` | `0.5` | 参数块被更新的概率（50% 跳过）|
| `--lr` | `0.001` | 学习率 |
| `--max_epoch` | `-1`（数据集默认）| 最大训练轮数 |
| `--n_runs` | `1` | 每个优化器重复次数 |
| `--device` | `0` | GPU id，`-1` 使用 CPU |
| `--seed` | `0` | 随机种子 |

---

## 结果文件

| 文件 | 说明 |
|------|------|
| `results/<exp_name>_results.json` | 每次训练的 loss 历史和元数据 |
| `results/<dataset>_comparison_results.json` | 汇总所有对比运行的结果 |
| `results/<dataset>_loss_comparison.png` | Adam vs SkipUpdate loss 曲线对比图 |
| `checkpoints/<exp_name>.pt` | 模型权重 |

---

## 参考

- 原论文：*On Surprising Effectiveness of Masking Updates in Adaptive Optimizers*, Google & Northwestern University
- SkipUpdate 对应论文中的 Section 3.1 和 Algorithm 1（`p=0.5`, `s=2`）
