# 快速使用指南 - 综合消融实验

## 🚀 快速开始

### 1. 运行聚合器对比实验（推荐首次测试）
```bash
python run_comprehensive_ablation.py --dataset trace --ablation aggregator
```

### 2. 运行完整消融实验（所有4个维度）
```bash
python run_comprehensive_ablation.py --dataset trace
```

### 3. 分析结果
```bash
python analyze_comprehensive_ablation.py
```

## 📊 实验维度

| 维度 | 变体 | 说明 |
|------|------|------|
| **aggregator** | mean, max, sum | 聚合器对比 |
| **layers** | 1, 2, 3, 4 | 层数对比 |
| **edge_recon** | with, without | 边重建作用 |
| **representation** | concat, last | 表示模式对比 |

## 📁 结果位置

- **CSV结果**: `ablation_study_comprehensive/{dimension}/{dimension}_metrics.csv`
- **检查点**: `ablation_study_comprehensive/{dimension}/checkpoints/`
- **LaTeX表格**: `ablation_study_comprehensive/latex_tables/`
- **图表**: `ablation_study_comprehensive/plots/`
- **汇总报告**: `ablation_study_comprehensive/summary_report_*.txt`

## 🔧 常用命令

```bash
# 仅测试mean和max聚合器
python run_comprehensive_ablation.py --dataset trace --ablation aggregator --aggregators mean max

# 仅测试2层和3层
python run_comprehensive_ablation.py --dataset trace --ablation layers --layer-range 2 3

# 测试边重建+表示模式
python run_comprehensive_ablation.py --dataset trace --ablation edge_recon representation

# 分析特定维度
python analyze_comprehensive_ablation.py --dimension aggregator
```

## ⚠️ 注意事项

1. **首次运行建议**: 先测试单个维度（如aggregator），确认无误后再运行完整实验
2. **时间估算**: 完整实验（11个变体）在trace数据集上可能需要数小时
3. **检查点复用**: 已训练的模型会自动跳过，可以中断后继续
4. **依赖检查**: 分析脚本需要matplotlib和seaborn

## 📝 文件说明

- `comprehensive_ablation_study.py` - 核心框架
- `run_comprehensive_ablation.py` - 运行脚本
- `analyze_comprehensive_ablation.py` - 分析脚本
- `model/autoencoder_graphsage_denosing_ablation.py` - 支持新参数的模型
