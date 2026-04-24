# 文件同步指南

## 同步到 ncut 服务器

### 方法一：使用自动化脚本（推荐）

#### Windows PowerShell
```powershell
# 在 PowerShell 中运行
.\sync_to_ncut.ps1
```

#### Git Bash / WSL
```bash
# 在 Git Bash 或 WSL 中运行
bash sync_to_ncut.sh
```

---

### 方法二：手动使用 scp 命令

#### 1. 同步消融实验结果目录
```bash
scp -r ablation_study_comprehensive ncut@ncut:/home/ncut/py_workspace/NIMBLE/
```

#### 2. 同步新增的脚本文件
```bash
scp comprehensive_ablation_study.py \
    run_comprehensive_ablation.py \
    analyze_comprehensive_ablation.py \
    simple_analyze_ablation.py \
    clean_ablation_checkpoints.py \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/
```

#### 3. 同步修改的核心文件
```bash
scp diy_train.py diy_eval.py ncut@ncut:/home/ncut/py_workspace/NIMBLE/

scp model/autoencoder_graphsage_denosing_ablation.py \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/model/
```

#### 4. 同步文档文件
```bash
scp ABLATION_QUICKSTART.md \
    CHECKPOINT_PATH_FIX.md \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/
```

#### 5. 同步分析报告
```bash
scp ablation_study_comprehensive/COMPREHENSIVE_ANALYSIS_REPORT.md \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/ablation_study_comprehensive/
```

---

### 方法三：使用 rsync（如果已安装）

```bash
# 同步整个实验结果目录（更高效，支持增量同步）
rsync -avz --progress ablation_study_comprehensive/ \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/ablation_study_comprehensive/

# 同步所有Python脚本
rsync -avz --progress \
    comprehensive_ablation_study.py \
    run_comprehensive_ablation.py \
    analyze_comprehensive_ablation.py \
    simple_analyze_ablation.py \
    clean_ablation_checkpoints.py \
    diy_train.py \
    diy_eval.py \
    ncut@ncut:/home/ncut/py_workspace/NIMBLE/
```

---

## 需要同步的文件清单

### 新增文件（消融实验框架）
- ✅ `comprehensive_ablation_study.py` - 综合消融实验核心框架
- ✅ `run_comprehensive_ablation.py` - 运行脚本
- ✅ `analyze_comprehensive_ablation.py` - 原始分析脚本
- ✅ `simple_analyze_ablation.py` - 简化分析脚本（无matplotlib依赖）
- ✅ `clean_ablation_checkpoints.py` - 清理检查点工具

### 修改文件
- ✅ `diy_train.py` - 支持消融实验参数配置
- ✅ `diy_eval.py` - 优先使用消融模型
- ✅ `model/autoencoder_graphsage_denosing_ablation.py` - 添加新参数支持

### 文档文件
- ✅ `ABLATION_QUICKSTART.md` - 快速使用指南
- ✅ `CHECKPOINT_PATH_FIX.md` - 问题修复文档
- ✅ `SYNC_GUIDE.md` - 本文件

### 实验结果（完整目录）
- ✅ `ablation_study_comprehensive/` - 包含所有结果、分析和LaTeX表格
  - `aggregator/` - 聚合器对比结果
  - `layers/` - 层数对比结果
  - `edge_recon/` - 边重建对比结果
  - `representation/` - 表示模式对比结果
  - `latex_tables_combined/` - LaTeX表格
  - `combined_analysis.csv` - 综合分析数据
  - `COMPREHENSIVE_ANALYSIS_REPORT.md` - 详细分析报告

---

## 验证同步

同步完成后，在远程服务器上验证：

```bash
ssh ncut@ncut

cd /home/ncut/py_workspace/NIMBLE

# 检查文件是否存在
ls -lh comprehensive_ablation_study.py
ls -lh run_comprehensive_ablation.py
ls -lh ablation_study_comprehensive/

# 检查分析报告
cat ablation_study_comprehensive/COMPREHENSIVE_ANALYSIS_REPORT.md
```

---

## 注意事项

1. **检查点文件较大**：`ablation_study_comprehensive/` 目录包含训练好的检查点文件（.pt），可能有几百MB，同步需要时间
2. **SSH密钥**：如果尚未配置SSH密钥，需要多次输入密码。建议配置SSH密钥认证
3. **网络稳定性**：确保网络连接稳定，避免同步中断
4. **增量同步**：如果需要多次同步，推荐使用 `rsync` 命令，支持增量同步，更高效

---

## SSH密钥配置（可选，避免重复输入密码）

```bash
# 在本地生成SSH密钥（如果还没有）
ssh-keygen -t rsa -b 4096

# 将公钥复制到远程服务器
ssh-copy-id ncut@ncut

# 测试免密登录
ssh ncut@ncut
```
