# ⚡ 快速修复参考

## 🐛 问题

```
[ablation] 训练失败: mat1 and mat2 shapes cannot be multiplied (785330x256 and 192x64)
```

**受影响**: No GraphSAGE 和 Baseline 模型  
**原因**: SimpleGCNEncoder 维度不匹配

---

## ✅ 修复

**文件**: `model/autoencoder_graphsage_denosing_ablation.py`

### 修复1: SimpleGCNEncoder

```diff
- self.fc_out = nn.Linear(hidden_dim, out_dim)
- h = self.fc_out(h)
+ # 移除 fc_out，直接输出 hidden_dim
```

### 修复2: encoder_to_decoder 维度

```diff
+ if use_graphsage:
+     encoder_out_dim = hidden_dim
+ else:
+     encoder_out_dim = hidden_dim * n_layers
- self.encoder_to_decoder = nn.Linear(dec_in_dim * n_layers, dec_in_dim, bias=False)
+ self.encoder_to_decoder = nn.Linear(encoder_out_dim, dec_in_dim, bias=False)
```

### 修复3: edge_recon_fc 维度

```diff
+ if use_graphsage:
+     edge_fc_in_dim = hidden_dim * 2
+ else:
+     edge_fc_in_dim = hidden_dim * n_layers * 2
- self.edge_recon_fc = nn.Sequential(
-     nn.Linear(hidden_dim * n_layers * 2, hidden_dim),
+ self.edge_recon_fc = nn.Sequential(
+     nn.Linear(edge_fc_in_dim, hidden_dim),
```

### 修复4: compute_loss 中的表示

```diff
- enc_rep = torch.cat(all_hidden, dim=1)
- rep = self.encoder_to_decoder(enc_rep)
+ enc_rep_concat = torch.cat(all_hidden, dim=1)
+ rep = self.encoder_to_decoder(enc_rep_concat)
- sample_src = enc_rep[...]
- sample_dst = enc_rep[...]
+ sample_src = enc_rep_concat[...]
+ sample_dst = enc_rep_concat[...]
```

---

## 🧪 验证

```bash
# 运行测试
python test_ablation_fix.py

# 预期输出
# ✅ SimpleGCNEncoder 测试通过！
# ✅ 所有变体测试通过！
# ✅ 维度一致性测试通过！
# ✅ 所有测试通过！修复成功！
```

---

## 🚀 运行实验

```bash
# 运行完整实验
python run_ablation_study.py

# 查看结果
cat ablation_study/ablation_analysis_*.txt
```

---

## 📊 预期结果

所有4个模型都应该能正常训练：

| 模型 | 状态 |
|------|------|
| Full (GraphSAGE + Denoising) | ✅ |
| No Denoising (GraphSAGE) | ✅ |
| No GraphSAGE (GCN + Denoising) | ✅ 修复 |
| Baseline (GCN) | ✅ 修复 |

---

## 📝 详细信息

- 完整修复报告: `BUGFIX_REPORT.md`
- 修复总结: `FIX_SUMMARY.md`
- 消融实验指南: `ABLATION_STUDY_GUIDE.md`

---

**修复日期**: 2024-12-08  
**版本**: 1.1

