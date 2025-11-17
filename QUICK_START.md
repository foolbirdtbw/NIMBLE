# 快速开始：替换GAT架构

本指南将帮助您快速替换GAT架构以优化系统性能。

## 一、三种架构对比

| 架构 | 优势 | 适用场景 | 预期AUC提升 |
|-----|------|---------|------------|
| **Graph Transformer** | 全局注意力，表达能力强 | 中等规模图，复杂模式 | +2-5% |
| **GraphSAGE** | 内存友好，训练快速 | 大规模图，内存受限 | +0.5-2% |
| **GCNII** | 解决过平滑，支持深层网络 | 需要深层特征提取 | +0.5-2% |

## 二、快速替换步骤（3步）

### 步骤1: 选择架构

根据您的需求选择：
- **追求最高性能** → Graph Transformer
- **内存/速度优先** → GraphSAGE  
- **需要深层网络** → GCNII

### 步骤2: 修改导入

在 `model/autoencoder.py` 中修改：

**原代码**:
```python
from .gin import GIN
self.encoder = GIN(...)
```

**替换为 Graph Transformer**:
```python
from .graph_transformer import GraphTransformer
self.encoder = GraphTransformer(...)
```

**替换为 GraphSAGE**:
```python
from .graphsage import GraphSAGE
self.encoder = GraphSAGE(...)
```

**替换为 GCNII**:
```python
from .gcnii import GCNII
self.encoder = GCNII(...)
```

### 步骤3: 运行训练

```bash
python train.py --dataset wget
python eval.py --dataset wget
```

## 三、完整示例

### 示例1: 使用Graph Transformer

```python
# 在 model/autoencoder.py 的 GMAEModel.__init__ 中

# 替换编码器
self.encoder = GraphTransformer(
    n_dim=n_dim,
    e_dim=e_dim,
    hidden_dim=enc_num_hidden,
    out_dim=enc_num_hidden,
    n_layers=n_layers,
    n_heads=enc_nhead,
    n_heads_out=enc_nhead,
    concat_out=True,
    activation=activation,
    feat_drop=feat_drop,
    attn_drop=0.1,  # 可以适当增加
    negative_slope=negative_slope,
    residual=residual,
    norm=create_norm(norm),
    encoding=True,
)

# 替换解码器（可选，也可以继续用GIN）
self.decoder = GraphTransformer(
    n_dim=dec_in_dim,
    e_dim=e_dim,
    hidden_dim=dec_num_hidden,
    out_dim=n_dim,
    n_layers=1,
    n_heads=n_heads,
    n_heads_out=1,
    concat_out=True,
    activation=activation,
    feat_drop=feat_drop,
    attn_drop=0.0,
    negative_slope=negative_slope,
    residual=residual,
    norm=create_norm(norm),
    encoding=False,
)
```

### 示例2: 使用GraphSAGE（适合大规模图）

```python
self.encoder = GraphSAGE(
    n_dim=n_dim,
    e_dim=e_dim,
    hidden_dim=enc_num_hidden,
    out_dim=enc_num_hidden,
    n_layers=n_layers,
    n_heads=enc_nhead,
    n_heads_out=enc_nhead,
    concat_out=True,
    activation=activation,
    feat_drop=feat_drop,
    attn_drop=0.0,
    negative_slope=negative_slope,
    residual=residual,
    norm=create_norm(norm),
    encoding=True,
    aggregator='mean'  # 可选: 'mean', 'max', 'sum'
)
```

### 示例3: 使用GCNII（适合深层网络）

```python
self.encoder = GCNII(
    n_dim=n_dim,
    e_dim=e_dim,
    hidden_dim=enc_num_hidden,
    out_dim=enc_num_hidden,
    n_layers=n_layers,
    n_heads=enc_nhead,
    n_heads_out=enc_nhead,
    concat_out=True,
    activation=activation,
    feat_drop=feat_drop,
    attn_drop=0.0,
    negative_slope=negative_slope,
    residual=residual,
    norm=create_norm(norm),
    encoding=True,
    alpha=0.1,   # 初始残差权重
    lamda=0.5   # 恒等映射权重
)
```

## 四、混合架构策略

可以尝试编码器和解码器使用不同架构：

```python
# 编码器用Graph Transformer（强表达能力）
self.encoder = GraphTransformer(...)

# 解码器用GraphSAGE（快速重构）
self.decoder = GraphSAGE(...)
```

## 五、性能调优建议

### Graph Transformer
- `attn_drop`: 0.1-0.3（防止过拟合）
- `n_heads`: 4-8（保持4即可）
- `n_layers`: 3-5（根据图大小调整）

### GraphSAGE
- `aggregator`: 'mean'（默认）或'max'（更激进）
- `n_heads`: 可以适当减少到2-4
- `n_layers`: 2-4（通常不需要太深）

### GCNII
- `alpha`: 0.1-0.2（初始残差权重）
- `lamda`: 0.3-0.7（恒等映射权重）
- `n_layers`: 可以增加到6-10层

## 六、验证替换成功

替换后，检查以下几点：

1. **导入成功**: 没有ImportError
2. **模型创建成功**: 没有维度错误
3. **前向传播成功**: 可以正常计算loss
4. **训练正常**: loss正常下降

## 七、常见问题

### Q1: 内存不足怎么办？
**A**: 使用GraphSAGE，或减少batch size

### Q2: 训练太慢？
**A**: 使用GraphSAGE，或减少层数

### Q3: 性能没有提升？
**A**: 尝试调整超参数，或尝试其他架构

### Q4: 维度不匹配错误？
**A**: 检查`hidden_dim`是否能被`n_heads`整除

## 八、参考文件

- `ARCHITECTURE_REPLACEMENT_GUIDE.md` - 详细指南
- `model/graph_transformer.py` - Graph Transformer实现
- `model/graphsage.py` - GraphSAGE实现
- `model/gcnii.py` - GCNII实现
- `model/autoencoder_with_transformer.py` - 完整示例

## 九、下一步

1. 选择一个架构进行测试
2. 记录性能指标（AUC、训练时间、内存）
3. 尝试超参数调优
4. 对比不同架构的效果
5. 选择最佳架构用于生产环境

祝您优化顺利！🚀

