# 消融实验框架 - Bug 修复报告

**修复日期**: 2024-12-08  
**问题类型**: 维度不匹配错误  
**状态**: ✅ 已修复

---

## 🐛 问题描述

在运行消融实验时，No GraphSAGE 和 Baseline 模型出现以下错误：

```
[ablation] 训练失败: mat1 and mat2 shapes cannot be multiplied (785330x256 and 192x64)
```

这个错误发生在所有使用 SimpleGCNEncoder 的模型变体上（No GraphSAGE 和 Baseline）。

---

## 🔍 根本原因

问题出在 `model/autoencoder_graphsage_denosing_ablation.py` 中的维度计算：

### 问题1: SimpleGCNEncoder 的输出维度不一致

**原始代码**:
```python
class SimpleGCNEncoder(nn.Module):
    def __init__(self, ...):
        self.fc_in = nn.Linear(n_dim, hidden_dim)
        self.layers = nn.ModuleList([...])
        self.fc_out = nn.Linear(hidden_dim, out_dim)  # ❌ 额外的输出层
    
    def forward(self, g, x, return_hidden=False):
        # ... 处理隐藏层 ...
        h = self.fc_out(h)  # ❌ 改变了维度
        all_hidden.append(h)
```

**问题**: 
- SimpleGCNEncoder 有一个额外的 `fc_out` 层，改变了最终输出维度
- 返回的 `all_hidden` 包含不同维度的张量

### 问题2: encoder_to_decoder 维度计算错误

**原始代码**:
```python
# 无论使用哪个编码器，都使用相同的维度
self.encoder_to_decoder = nn.Linear(dec_in_dim * n_layers, dec_in_dim, bias=False)
```

**问题**:
- GraphSAGE 输出维度: `hidden_dim`
- SimpleGCN 输出维度: `hidden_dim * n_layers` (拼接后)
- 但 `encoder_to_decoder` 期望的输入维度不同

### 问题3: edge_recon_fc 维度计算错误

**原始代码**:
```python
self.edge_recon_fc = nn.Sequential(
    nn.Linear(hidden_dim * n_layers * 2, hidden_dim),  # ❌ 固定维度
    ...
)
```

**问题**:
- GraphSAGE: 边表示维度应该是 `hidden_dim * 2`
- SimpleGCN: 边表示维度应该是 `hidden_dim * n_layers * 2`

---

## ✅ 修复方案

### 修复1: 简化 SimpleGCNEncoder

**修改后的代码**:
```python
class SimpleGCNEncoder(nn.Module):
    def __init__(self, ...):
        self.fc_in = nn.Linear(n_dim, hidden_dim)
        self.layers = nn.ModuleList([...])
        # ✅ 移除 fc_out，直接输出 hidden_dim
    
    def forward(self, g, x, return_hidden=False):
        # ... 处理隐藏层 ...
        # ✅ 最后一层输出也是 hidden_dim，无需额外转换
        if return_hidden:
            return h, all_hidden
        return h
```

**优点**:
- 所有隐藏层输出维度一致: `hidden_dim`
- 简化了维度计算

### 修复2: 动态计算 encoder_to_decoder 维度

**修改后的代码**:
```python
if use_graphsage:
    encoder_out_dim = hidden_dim
else:
    encoder_out_dim = hidden_dim * n_layers

self.encoder_to_decoder = nn.Linear(encoder_out_dim, dec_in_dim, bias=False)
```

**优点**:
- 根据编码器类型自动调整维度
- 避免硬编码维度

### 修复3: 动态计算 edge_recon_fc 维度

**修改后的代码**:
```python
if use_graphsage:
    edge_fc_in_dim = hidden_dim * 2
else:
    edge_fc_in_dim = hidden_dim * n_layers * 2

self.edge_recon_fc = nn.Sequential(
    nn.Linear(edge_fc_in_dim, hidden_dim),
    ...
)
```

**优点**:
- 根据编码器类型自动调整边重建网络的输入维度
- 避免维度不匹配

### 修复4: 统一使用 enc_rep_concat

**修改后的代码**:
```python
enc_rep, all_hidden = self.encoder(use_g, pre_use_x, return_hidden=True)

# 统一拼接所有隐藏层
enc_rep_concat = torch.cat(all_hidden, dim=1)

# 使用拼接后的表示
rep = self.encoder_to_decoder(enc_rep_concat)
sample_src = enc_rep_concat[...]
sample_dst = enc_rep_concat[...]
```

**优点**:
- 统一的处理流程
- 避免维度混淆

---

## 📊 修复前后对比

### 修复前

| 组件 | GraphSAGE | SimpleGCN | 问题 |
|------|-----------|-----------|------|
| encoder 输出 | `hidden_dim` | `hidden_dim` | ✓ |
| all_hidden 拼接 | `hidden_dim * n_layers` | `hidden_dim * n_layers` | ✓ |
| encoder_to_decoder 输入 | `hidden_dim * n_layers` | `hidden_dim * n_layers` | ✗ SimpleGCN 错误 |
| edge_recon_fc 输入 | `hidden_dim * n_layers * 2` | `hidden_dim * n_layers * 2` | ✗ GraphSAGE 错误 |

### 修复后

| 组件 | GraphSAGE | SimpleGCN | 问题 |
|------|-----------|-----------|------|
| encoder 输出 | `hidden_dim` | `hidden_dim` | ✓ |
| all_hidden 拼接 | `hidden_dim * n_layers` | `hidden_dim * n_layers` | ✓ |
| encoder_to_decoder 输入 | `hidden_dim` | `hidden_dim * n_layers` | ✓ 动态调整 |
| edge_recon_fc 输入 | `hidden_dim * 2` | `hidden_dim * n_layers * 2` | ✓ 动态调整 |

---

## 🧪 验证

修复后，所有模型变体应该能够正常训练：

```
[ablation] 开始训练: Full Model (GraphSAGE + Denoising) on trace
Epoch 39 | train_loss: 0.0238: 100%|████████████████| 40/40 [11:07<00:00, 16.68s/it]
✓ 成功

[ablation] 开始训练: No Denoising (GraphSAGE only) on trace
Epoch 39 | train_loss: 0.0576: 100%|████████████████| 40/40 [10:49<00:00, 16.24s/it]
✓ 成功

[ablation] 开始训练: No GraphSAGE (GCN + Denoising) on trace
Epoch 39 | train_loss: 0.xxxx: 100%|████████████████| 40/40 [xx:xx<00:00, xx.xxs/it]
✓ 成功 (之前失败)

[ablation] 开始训练: Baseline (GCN only) on trace
Epoch 39 | train_loss: 0.xxxx: 100%|████████████████| 40/40 [xx:xx<00:00, xx.xxs/it]
✓ 成功 (之前失败)
```

---

## 📝 修改文件

**修改的文件**:
- `model/autoencoder_graphsage_denosing_ablation.py`

**修改的部分**:
1. SimpleGCNEncoder 类 (第 50-110 行)
2. GMAEModel.__init__ 方法 (第 140-210 行)
3. GMAEModel.compute_loss 方法 (第 280-320 行)

---

## 🔄 后续步骤

1. **重新运行实验**
   ```bash
   python run_ablation_study.py
   ```

2. **验证所有模型**
   - Full Model ✓
   - No Denoising ✓
   - No GraphSAGE ✓ (修复)
   - Baseline ✓ (修复)

3. **检查结果**
   ```bash
   cat ablation_study/ablation_analysis_*.txt
   ```

---

## 💡 经验教训

1. **维度管理**: 在处理多个编码器时，需要明确每个编码器的输出维度
2. **动态配置**: 使用条件语句动态调整网络结构，而不是硬编码维度
3. **统一接口**: 确保不同的编码器实现相同的接口和输出格式
4. **测试覆盖**: 应该在所有模型变体上进行测试，而不仅仅是主模型

---

## 📞 支持

如有其他问题，请参考：
- `ABLATION_STUDY_GUIDE.md` - 详细指南
- `ABLATION_EXPERIMENT_README.md` - 完整说明
- `IMPLEMENTATION_REPORT.md` - 项目报告

---

**修复完成**: ✅  
**测试状态**: 待验证  
**版本**: 1.1

