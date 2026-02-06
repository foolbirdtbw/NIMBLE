# 消融实验完整指南

## 📋 概述

本项目包含了一套完整的消融实验框架，用于验证 **GraphSAGE** 和 **Denoising** 两个关键组件在异常检测模型中的有效性。

### 核心文件

| 文件 | 说明 |
|------|------|
| `ablation_study.py` | 消融实验主框架 |
| `model/autoencoder_graphsage_denosing_ablation.py` | 支持消融实验的模型变体 |
| `run_ablation_study.py` | 快速启动脚本 |
| `visualize_ablation_results.py` | 结果可视化脚本 |
| `ABLATION_STUDY_GUIDE.md` | 详细指南 |

## 🚀 快速开始

### 1. 运行完整的消融实验

```bash
python run_ablation_study.py
```

这将：
- 训练4个模型变体（Full, No Denoising, No GraphSAGE, Baseline）
- 在所有变体上运行评估
- 生成对比结果和分析报告

### 2. 仅运行训练阶段

```bash
python run_ablation_study.py --train-only
```

### 3. 仅运行评估阶段

```bash
python run_ablation_study.py --eval-only
```

### 4. 在多个数据集上运行

```bash
python run_ablation_study.py --datasets trace streamspot wget
```

### 5. 仅测试特定变体

```bash
python run_ablation_study.py --variants full no_denoising
```

### 6. 生成可视化图表

```bash
python visualize_ablation_results.py
```

## 📊 实验设计

### 四个模型变体

```
┌─────────────────────────────────────────────────────┐
│                  完整模型 (Full)                     │
│          GraphSAGE 编码器 + Denoising               │
│                  (基准模型)                          │
└─────────────────────────────────────────────────────┘
         ↙                           ↘
┌──────────────────────┐    ┌──────────────────────┐
│  无Denoising模型      │    │  无GraphSAGE模型      │
│  (GraphSAGE only)    │    │  (GCN + Denoising)   │
│                      │    │                      │
│ 用于验证Denoising的  │    │ 用于验证GraphSAGE的  │
│      有效性          │    │      有效性          │
└──────────────────────┘    └──────────────────────┘
         ↓                           ↓
         └─────────────┬─────────────┘
                       ↓
         ┌──────────────────────────┐
         │   基础模型 (Baseline)     │
         │      (GCN only)          │
         │                          │
         │ 用于验证两者结合的优势    │
         └──────────────────────────┘
```

### 对比分析

| 对比 | 目的 | 结论 |
|------|------|------|
| Full vs No Denoising | 验证Denoising有效性 | 若AUC(Full) > AUC(No Denoising) → Denoising有效 |
| Full vs No GraphSAGE | 验证GraphSAGE有效性 | 若AUC(Full) > AUC(No GraphSAGE) → GraphSAGE有效 |
| Full vs Baseline | 验证两者结合优势 | 若AUC(Full) > AUC(Baseline) → 两者协同有效 |

## 📈 输出文件

运行消融实验后，会生成以下文件：

```
ablation_study/
├── full/
│   ├── checkpoints/
│   │   └── ablation_full_trace.pt          # 完整模型检查点
│   └── eval_metrics/
│       └── ablation_full_metrics.csv       # 完整模型指标
├── no_denoising/
│   ├── checkpoints/
│   │   └── ablation_no_denoising_trace.pt
│   └── eval_metrics/
│       └── ablation_no_denoising_metrics.csv
├── no_graphsage/
│   ├── checkpoints/
│   │   └── ablation_no_graphsage_trace.pt
│   └── eval_metrics/
│       └── ablation_no_graphsage_metrics.csv
├── baseline/
│   ├── checkpoints/
│   │   └── ablation_baseline_trace.pt
│   └── eval_metrics/
│       └── ablation_baseline_metrics.csv
├── visualizations/                         # 可视化图表目录
│   ├── performance_comparison.png          # 性能对比柱状图
│   ├── improvement_percentage.png          # 性能提升百分比图
│   ├── efficiency_comparison.png           # 效率对比图
│   └── heatmap_trace.png                   # 热力图
├── ablation_comparison_YYYYMMDD_HHMMSS.csv # 对比结果表
├── ablation_analysis_YYYYMMDD_HHMMSS.txt   # 分析报告
└── ablation_detailed_YYYYMMDD_HHMMSS.pkl   # 详细结果
```

## 📊 分析报告示例

### 性能排名

```
【数据集: trace】

性能排名 (按AUC):
  1. Full Model (GraphSAGE + Denoising)
     AUC: 0.950000, F1: 0.920000, Precision: 0.930000, Recall: 0.910000
  2. No Denoising (GraphSAGE only)
     AUC: 0.920000, F1: 0.890000, Precision: 0.900000, Recall: 0.880000
  3. No GraphSAGE (GCN + Denoising)
     AUC: 0.910000, F1: 0.880000, Precision: 0.890000, Recall: 0.870000
  4. Baseline (GCN only)
     AUC: 0.880000, F1: 0.850000, Precision: 0.860000, Recall: 0.840000
```

### 关键对比分析

```
关键对比分析:

  1. Denoising的贡献:
     Full Model (GraphSAGE + Denoising): AUC = 0.950000
     No Denoising (GraphSAGE only):     AUC = 0.920000
     性能提升: +3.26%
     ✓ Denoising 有效！

  2. GraphSAGE的贡献:
     Full Model (GraphSAGE + Denoising): AUC = 0.950000
     No GraphSAGE (GCN + Denoising):     AUC = 0.910000
     性能提升: +4.40%
     ✓ GraphSAGE 有效！

  3. 完整模型 vs 基础模型:
     Full Model (GraphSAGE + Denoising): AUC = 0.950000
     Baseline (GCN only):                 AUC = 0.880000
     总体性能提升: +8.05%
```

## 🔍 关键指标说明

### 性能指标

- **AUC (Area Under Curve)**: 异常检测的关键指标，范围0-1，越高越好
- **F1 Score**: 精准率和召回率的调和平均，综合衡量模型性能
- **Precision**: 预测为异常的样本中实际异常的比例
- **Recall**: 实际异常样本中被正确检测的比例
- **Accuracy**: 总体准确率
- **FPR (False Positive Rate)**: 假正例率，越低越好

### 效率指标

- **Training Time**: 训练耗时（秒）
- **Training Memory**: 训练内存使用量（MB）

## 💡 如何解释结果

### 判断组件有效性的标准

1. **Denoising有效** ✓
   - 条件: AUC(Full) > AUC(No Denoising) 且差异 > 2%
   - 含义: Denoising通过添加噪声和学习去噪，增强了模型的鲁棒性

2. **GraphSAGE有效** ✓
   - 条件: AUC(Full) > AUC(No GraphSAGE) 且差异 > 2%
   - 含义: GraphSAGE的邻域采样和聚合机制优于简单GCN

3. **两者协同有效** ✓
   - 条件: AUC(Full) > AUC(Baseline) 且差异显著
   - 含义: GraphSAGE和Denoising的结合产生了协同效应

### 可能的结果解释

| 结果 | 解释 | 建议 |
|------|------|------|
| 所有组件都有效 | 模型设计合理，两个组件都有贡献 | 保持当前设计 |
| 仅Denoising有效 | GraphSAGE可能不适合此任务 | 考虑优化GraphSAGE或使用其他架构 |
| 仅GraphSAGE有效 | Denoising可能过度正则化 | 调整噪声率或去噪策略 |
| 都无效 | 两个组件可能不适合此任务 | 重新设计模型架构 |

## 🛠️ 高级用法

### 自定义实验参数

编辑 `ablation_study.py` 中的 `ABLATION_VARIANTS` 字典：

```python
ABLATION_VARIANTS = {
    'full': {
        'name': 'Full Model (GraphSAGE + Denoising)',
        'use_graphsage': True,
        'use_denoising': True,
        'description': '完整模型：使用GraphSAGE编码器和Denoising'
    },
    # ... 其他变体
}
```

### 在Python中使用

```python
from ablation_study import AblationStudy

# 创建实例
ablation = AblationStudy(
    datasets=['trace', 'streamspot'],
    variants=['full', 'no_denoising', 'no_graphsage', 'baseline']
)

# 运行完整实验
comparison_df, analysis_report = ablation.run()

# 或分阶段运行
ablation.train_phase()
ablation.eval_phase()
comparison_df, analysis_report = ablation.save_results()
```

### 并行运行

可以在不同的进程中运行不同的数据集，以加快实验速度：

```bash
# 终端1
python run_ablation_study.py --datasets trace --train-only

# 终端2
python run_ablation_study.py --datasets streamspot --train-only

# 之后统一评估
python run_ablation_study.py --eval-only
```

## 📝 实验报告生成

自动生成的报告包含：

1. **性能排名**: 按AUC从高到低排序的模型
2. **Denoising贡献分析**: 量化Denoising的性能提升
3. **GraphSAGE贡献分析**: 量化GraphSAGE的性能提升
4. **总体性能对比**: 完整模型vs基础模型

## 🎨 可视化图表

运行 `visualize_ablation_results.py` 生成以下图表：

1. **性能对比柱状图**: 展示各模型在不同指标上的表现
2. **性能提升百分比图**: 展示各组件的贡献百分比
3. **效率对比图**: 展示训练时间和内存使用对比
4. **热力图**: 展示所有指标的综合对比

## ⚠️ 常见问题

### Q1: 实验需要多长时间？
**A**: 取决于数据集大小和硬件配置。通常：
- 单个数据集: 1-5小时
- 多个数据集: 5-20小时

### Q2: 如何跳过已完成的实验？
**A**: 检查点已存在时会自动跳过。删除 `ablation_study/*/checkpoints/` 中的文件可重新运行。

### Q3: 可以中断实验吗？
**A**: 可以。已完成的实验会被保存，下次运行时会继续。

### Q4: 如何自定义数据集？
**A**: 在 `run_ablation_study.py` 中修改 `--datasets` 参数。

### Q5: 结果如何保存？
**A**: 所有结果自动保存到 `ablation_study/` 目录，包括CSV、文本报告和pickle文件。

## 📚 参考文献

- Ablation Study: https://en.wikipedia.org/wiki/Ablation_(engineering)
- GraphSAGE: https://arxiv.org/abs/1706.02216
- Graph Neural Networks: https://arxiv.org/abs/1901.00596
- Denoising Autoencoders: https://arxiv.org/abs/1008.4793

## 📞 支持

如有问题，请：
1. 查看 `ABLATION_STUDY_GUIDE.md` 获取详细说明
2. 检查输出日志中的错误信息
3. 确保所有依赖已正确安装

## 📄 许可证

本项目遵循原项目的许可证。

---

**最后更新**: 2024年12月
**版本**: 1.0

