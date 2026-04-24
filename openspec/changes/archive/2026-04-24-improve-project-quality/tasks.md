## 1. 修复关键 Bug

- [x] 1.1 修复 `utils/utils.py` 中 `determinstic` 拼写错误为 `deterministic`
- [x] 1.2 移除 `train.py` 中 `args.dataset = 'trace'` 的硬编码覆盖（约第 91 行）
- [x] 1.3 移除 `eval.py` 中 `args.dataset = 'trace'` 的硬编码覆盖（约第 90 行）

## 2. 集中超参数配置

- [x] 2.1 在 `utils/config.py` 中添加 `DATASET_DEFAULTS` 字典，包含 streamspot、wget、trace 的超参数
- [x] 2.2 修改 `train.py` 中的超参数 if-elif 链，改为从 `DATASET_DEFAULTS` 读取
- [x] 2.3 修改 `eval.py` 中的超参数 if-elif 链，改为从 `DATASET_DEFAULTS` 读取
- [x] 2.4 确保 CLI 参数优先级高于默认配置（用户指定值不被覆盖）

## 3. 消除全局可变状态

- [x] 3.1 将 `utils/trace_parser.py` 中的模块级 globals 封装为 `TraceParser` 类
- [x] 3.2 在 `trace_parser.py` 模块底部提供 `parse()` 便捷函数，保持向后兼容
- [x] 3.3 更新 `utils/loaddata.py` 中对 trace_parser 的调用（如有需要）

## 4. 修复文件 I/O

- [x] 4.1 修复 `utils/loaddata.py` 中所有裸 `open()` 调用，改用 `with` 上下文管理器
- [x] 4.2 修复 `utils/trace_parser.py` 中所有裸 `open()` 调用，改用 `with` 上下文管理器
- [x] 4.3 检查并修复其他文件中缺少上下文管理器的 `open()` 调用

## 5. 重构 wget_parser 重复代码

- [x] 5.1 分析 `parse_all_edges` 中 5 段 PROV 关系解析代码的共性差异
- [x] 5.2 提取验证规则为配置表（每种关系类型的节点类型约束）
- [x] 5.3 将重复代码重构为循环 + 验证规则表
- [x] 5.4 验证重构前后解析输出一致

## 6. 删除死代码

- [x] 6.1 删除 `model/pna.py`
- [x] 6.2 删除 `model/mlp.py`
- [x] 6.3 检查并确认无任何文件引用这两个模块

## 7. 建立测试基础设施

- [x] 7.1 在项目根目录创建 `tests/` 目录
- [x] 7.2 创建 `tests/__init__.py` 和 `conftest.py`（如需 fixtures）
- [x] 7.3 将 `pytest` 添加到 `requirements.txt`
- [x] 7.4 创建 `tests/test_wget_parser.py`，测试 wget 解析器基本功能
- [x] 7.5 创建 `tests/test_trace_parser.py`，测试 trace 解析器基本功能
- [x] 7.6 创建 `tests/test_streamspot_parser.py`，测试 streamspot 解析器基本功能
- [x] 7.7 创建 `tests/test_model.py`，测试模型前向传播（batched 和 entity 两种模式）
- [x] 7.8 运行 `pytest` 验证所有测试通过（20 passed）
