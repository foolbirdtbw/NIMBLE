## 为什么

MAGIC 项目作为学术论文的参考实现，当前存在多处影响正确性和可维护性的问题：包括 `torch.backends.cudnn.determinstic` 拼写错误导致确定性模式从未生效、入口点硬编码覆盖 CLI 参数、大量代码重复、全局可变状态、文件 I/O 缺少上下文管理器等。这些问题不仅影响代码质量，还可能导致训练结果不可复现。

## 变更内容

- **修复关键 Bug**：修正 `determinstic` 拼写错误，移除入口点中 `args.dataset = 'trace'` 的硬编码覆盖
- **重构重复代码**：将 `wget_parser.py` 中 5 段几乎相同的 PROV 关系解析逻辑合并为循环
- **消除全局可变状态**：将 `trace_parser.py` 的模块级 globals 改为类或函数局部状态
- **修复文件 I/O**：所有 `open()` 调用改用 `with` 上下文管理器
- **删除死代码**：移除未使用的 `pna.py` 和 `mlp.py`
- **集中配置**：将各数据集的超参数从 `train.py` 的行内硬编码提取为配置字典
- **添加测试基础设施**：建立基础单元测试框架，覆盖核心解析器和模型前向传播

## 功能 (Capabilities)

### 新增功能
- `testing-infrastructure`: 基础测试框架和首批核心功能测试
- `config-centralization`: 数据集超参数集中配置管理

### 修改功能
<!-- 没有现有规范级别的功能变更，此项目尚无 specs/ 目录 -->

## 影响

- `utils/utils.py`: 修复拼写错误
- `train.py` / `eval.py`: 移除硬编码、集中超参数配置
- `utils/wget_parser.py`: 大幅重构，消除重复代码
- `utils/trace_parser.py`: 消除全局可变状态，修复文件 I/O
- `utils/loaddata.py`: 修复文件 I/O 上下文管理器
- `model/pna.py` / `model/mlp.py`: 将被删除
- 新增 `tests/` 目录及相关配置
- 不影响训练/评估的输出结果（行为保持一致）
