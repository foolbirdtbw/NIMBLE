## 1. 时序编码器模块

- [x] 1.1 创建 `model/temporal_encoder.py`，实现 TemporalEncoder 类（GRU + predictor）
- [x] 1.2 添加单元测试验证 TemporalEncoder 的前向传播输出 shape 正确
- [x] 1.3 在 `model/autoencoder.py` 中增加 `--temporal` 参数支持，条件性加载 TemporalEncoder

## 2. 软差分与联合损失

- [x] 2.1 在 `model/autoencoder.py` 中实现软差分计算函数 `compute_differential(h_t, h_prev)`
- [x] 2.2 在 `model/autoencoder.py` 中实现联合损失计算 `L_total = L_feat + λ·L_temporal`
- [x] 2.3 修改 `compute_loss` 方法支持序列输入模式（接收图列表而非单图）
- [x] 2.4 验证联合损失的梯度能够正确回传到 GAT encoder 和 TemporalEncoder

## 3. 图序列训练流程

- [x] 3.1 创建 `model/train_sequence.py`，实现 `sequence_level_train` 函数
- [x] 3.2 实现滑动窗口序列构建逻辑（从 train_0~3 生成 window_size=3 的训练序列）
- [x] 3.3 创建 `train_sequence.py` 入口脚本，支持 `--temporal`、`--window_size`、`--lambda_temporal` 参数
- [ ] 3.4 在 trace 数据集上运行一轮序列训练，确认损失下降

## 4. 增强检测评估

- [x] 4.1 在 `model/eval_enhanced.py` 中实现增强特征拼接函数 `build_enhanced_features(h_seq)`
- [x] 4.2 修改 KNN 评估函数支持增强特征输入（192 维）
- [x] 4.3 创建 `eval_sequence.py` 入口脚本，支持 `--temporal` 参数和消融模式
- [ ] 4.4 在 trace 数据集上运行完整评估流程，输出 AUC/F1 指标

## 5. 消融实验与验证

- [x] 5.1 实现消融配置：仅 [h_t]（= 原始 MAGIC）、[h_t;Δh_t]、[h_t;Δh_t;r_t]
- [ ] 5.2 在 trace 数据集上运行三种消融配置，记录对比结果
- [ ] 5.3 在 THEIA 数据集上运行完整模型 + 消融实验
- [ ] 5.4 在 CADETS 数据集上运行完整模型 + 消融实验
- [ ] 5.5 汇总所有实验结果到表格，验证 T-MAGIC 全面优于 MAGIC

## 6. 向后兼容与代码质量

- [x] 6.1 验证原始 `train.py` 和 `eval.py` 在未修改后仍能正常运行
- [x] 6.2 为所有新增文件添加类型注解和文档字符串
- [x] 6.3 确保 `--temporal` 默认关闭，不影响原有行为
