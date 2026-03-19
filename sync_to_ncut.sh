#!/bin/bash
# 同步文件到 ncut 服务器的 Bash 脚本（可在 Git Bash 或 WSL 中使用）
# 用法: bash sync_to_ncut.sh

REMOTE_USER="ncut"
REMOTE_HOST="ncut"
REMOTE_PATH="/home/ncut/py_workspace/NIMBLE"
LOCAL_PATH="/c/CODE/WORKSPACE/PYTHON/NIMBLE"  # Git Bash 路径格式

echo "========================================"
echo "同步文件到 ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}"
echo "========================================"
echo ""

# 需要同步的文件和目录
ITEMS_TO_SYNC=(
    # 新增的消融实验框架脚本
    "comprehensive_ablation_study.py"
    "run_comprehensive_ablation.py"
    "analyze_comprehensive_ablation.py"
    "simple_analyze_ablation.py"
    "clean_ablation_checkpoints.py"
    
    # 修改的核心文件
    "model/autoencoder_graphsage_denosing_ablation.py"
    "diy_train.py"
    "diy_eval.py"
    
    # 快速使用指南
    "ABLATION_QUICKSTART.md"
    "CHECKPOINT_PATH_FIX.md"
    
    # 消融实验结果目录（完整同步）
    "ablation_study_comprehensive"
)

echo "将同步以下文件/目录:"
for item in "${ITEMS_TO_SYNC[@]}"; do
    echo "  - $item"
done
echo ""

read -p "确认开始同步? (yes/no): " confirm
if [ "$confirm" != "yes" ]; then
    echo "已取消同步"
    exit 0
fi

echo ""
echo "开始同步..."
echo ""

success_count=0
fail_count=0

for item in "${ITEMS_TO_SYNC[@]}"; do
    local_item="${LOCAL_PATH}/${item}"
    
    if [ ! -e "$local_item" ]; then
        echo "[跳过] $item (不存在)"
        continue
    fi
    
    echo "[同步] $item ..."
    
    # 确定是文件还是目录
    if [ -d "$local_item" ]; then
        # 目录 - 使用 scp -r
        scp -r "$local_item" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/"
    else {
        # 文件 - 需要保持目录结构
        remote_dir=$(dirname "$item")
        if [ "$remote_dir" != "." ]; then
            # 先确保远程目录存在
            ssh "${REMOTE_USER}@${REMOTE_HOST}" "mkdir -p ${REMOTE_PATH}/${remote_dir}"
        fi
        # 复制文件
        scp "$local_item" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/${item}"
    fi
    
    if [ $? -eq 0 ]; then
        echo "  ✓ 成功"
        ((success_count++))
    else
        echo "  ✗ 失败"
        ((fail_count++))
    fi
    echo ""
done

echo "========================================"
echo "同步完成!"
echo "成功: $success_count 项"
echo "失败: $fail_count 项"
echo "========================================"
