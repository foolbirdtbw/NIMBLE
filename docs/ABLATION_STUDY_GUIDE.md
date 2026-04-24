# GraphSAGE 和 Denoising 消融实验指南

## 概述

本消融实验旨在验证模型中 **GraphSAGE** 和 **Denoising** 两个关键组件的有效性。通过系统地移除这些组件，我们可以量化它们对模型性能的贡献。

## 实验设计

### 四个模型变体

| 变体 | 名称 | GraphSAGE | Denoising | 说明 |
|------|------|-----------|-----------|------|
| **full** | 完整模型 | ✓ | ✓ | 使用GraphSAGE编码器和Denoising |
| **no_denoising** | 无Denoising | ✓ | ✗ | 仅使用GraphSAGE编码器 |
| **no_graphsage** | 无GraphSAGE | ✗ | ✓ | 使用简单GCN编码器 + Denoising |
| **baseline** | 基础模型 | ✗ | ✗ | 仅使用简单GCN编码器 |

### 实验逻辑

```
完整模型 (Full)
    ├─ GraphSAGE + Denoising
    │
    ├─ 移除Denoising → 无Denoising模型
    │  └─ 对比: Full vs No Denoising
    │     → 证明Denoising的有效性
    │
    ├─ 移除GraphSAGE → 无GraphSAGE模型
    │  └─ 对比: Full vs No GraphSAGE
    │     → 证明GraphSAGE的有效性
    │
    └─ 移除两者 → 基础模型
       └─ 对比: Full vs Baseline
          → 证明两者结合的优势
```

## 关键指标

### 性能指标
- **AUC**: 异常检测的关键指标
- **F1 Score**: 精准率和召回率的调和平均
- **Precision**: 预测为异常的样本中实际异常的比例
- **Recall**: 实际异常样本中被正确检测的比例
- **Accuracy**: 总体准确率
- **FPR**: 假正例率

### 效率指标
- **Training Time**: 训练时间（秒）
- **Training Memory**: 训练内存使用量（MB）

## 使用方法

### 1. 基本使用

```python
from ablation_study import AblationStudy

# 创建消融实验实例
ablation = AblationStudy(
    datasets=['trace'],  # 可以添加多个数据集
    variants=['full', 'no_denoising', 'no_graphsage', 'baseline']
)

# 运行完整的消融实验
comparison_df, analysis_report = ablation.run()
```

### 2. 仅运行训练阶段

```python
ablation = AblationStudy(datasets=['trace'])
ablation.train_phase()
```

### 3. 仅运行评估阶段

```python
ablation = AblationStudy(datasets=['trace'])
ablation.eval_phase()
```

### 4. 自定义数据集和变体

```python
ablation = AblationStudy(
    datasets=['trace', 'streamspot', 'wget'],
    variants=['full', 'no_denoising']  # 仅测试这两个变体
)
ablation.run()
```

## 输出文件

消融实验会生成以下文件：

```
ablation_study/
├── full/
│   ├── checkpoints/
│   │   └── ablation_full_trace.pt
│   └── eval_metrics/
│       └── ablation_full_metrics.csv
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
├── ablation_comparison_YYYYMMDD_HHMMSS.csv  # 对比结果表
├── ablation_analysis_YYYYMMDD_HHMMSS.txt    # 分析报告
└── ablation_detailed_YYYYMMDD_HHMMSS.pkl    # 详细结果（pickle格式）
```

## 分析报告示例

分析报告会自动生成以下内容：

### 1. 性能排名
```
性能排名 (按AUC):
  1. Full Model (GraphSAGE + Denoising)
     AUC: 0.950000, F1: 0.920000, Precision: 0.930000, Recall: 0.910000
  2. No Denoising (GraphSAGE only)
     AUC: 0.920000, F1: 0.890000, Precision: 0.900000, Recall: 0.880000
  ...
```

### 2. Denoising的贡献
```
1. Denoising的贡献:
   Full Model (GraphSAGE + Denoising): AUC = 0.950000
   No Denoising (GraphSAGE only):     AUC = 0.920000
   性能提升: +3.26%
   ✓ Denoising 有效！
```

### 3. GraphSAGE的贡献
```
2. GraphSAGE的贡献:
   Full Model (GraphSAGE + Denoising): AUC = 0.950000
   No GraphSAGE (GCN + Denoising):     AUC = 0.910000
   性能提升: +4.40%
   ✓ GraphSAGE 有效！
```

### 4. 总体性能提升
```
3. 完整模型 vs 基础模型:
   Full Model (GraphSAGE + Denoising): AUC = 0.950000
   Baseline (GCN only):                 AUC = 0.880000
   总体性能提升: +8.05%
```

## 解释指标

### AUC (Area Under Curve)
- 范围: 0-1
- 越高越好
- 0.5: 随机分类
- 0.9+: 优秀
- 0.8-0.9: 很好
- 0.7-0.8: 一般

### F1 Score
- 范围: 0-1
- 精准率和召回率的调和平均
- 当精准率和召回率都重要时使用

### 性能提升百分比
- 正值: 新模型优于旧模型
- 负值: 新模型劣于旧模型
- 计算公式: `(新AUC - 旧AUC) / 旧AUC * 100%`

## 实验结论

### 如何判断组件有效性

1. **Denoising有效** (Full vs No Denoising)
   - 如果 AUC(Full) > AUC(No Denoising) 且差异显著（>2%）
   - 则Denoising有效

2. **GraphSAGE有效** (Full vs No GraphSAGE)
   - 如果 AUC(Full) > AUC(No GraphSAGE) 且差异显著（>2%）
   - 则GraphSAGE有效

3. **两者协同有效** (Full vs Baseline)
   - 如果 AUC(Full) > AUC(Baseline) 且差异显著
   - 则两个组件的结合是有效的

## 常见问题

### Q1: 为什么要使用GCN替代GraphSAGE？
**A**: GCN是一个更简单的图神经网络，用作对照组。这样可以隔离GraphSAGE的贡献，而不是其他因素。

### Q2: Denoising为什么要添加高斯噪声？
**A**: 添加噪声模拟真实数据中的不完美性。Denoising模块学习从噪声数据中恢复原始特征，这增强了模型的鲁棒性。

### Q3: 如果某个组件没有显著改进怎么办？
**A**: 这可能意味着：
- 该组件对当前任务不重要
- 该组件需要进一步优化
- 数据集特性不适合该组件

### Q4: 可以在多个数据集上运行消融实验吗？
**A**: 可以。在`AblationStudy`初始化时传入多个数据集即可。

## 高级用法

### 自定义变体

如果需要添加新的变体，修改 `ablation_study.py` 中的 `ABLATION_VARIANTS` 字典：

```python
ABLATION_VARIANTS = {
    'full': {...},
    'no_denoising': {...},
    'no_graphsage': {...},
    'baseline': {...},
    'custom_variant': {  # 新增
        'name': 'Custom Variant',
        'use_graphsage': True,
        'use_denoising': False,
        'description': '自定义变体描述'
    }
}
```

### 跳过已完成的实验

如果检查点已存在，消融实验会自动跳过训练阶段，直接进行评估。这样可以节省时间。

### 并行运行

可以在不同的进程中运行不同的数据集或变体，以加快实验速度。

## 参考文献

消融实验是深度学习中验证模型组件有效性的标准方法。相关参考：

- Ablation Study: https://en.wikipedia.org/wiki/Ablation_(engineering)
- Graph Neural Networks: https://arxiv.org/abs/1901.00596
- GraphSAGE: https://arxiv.org/abs/1706.02216

## 联系方式

如有问题，请参考主项目文档或联系开发团队。

