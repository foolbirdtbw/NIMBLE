# 同步文件到 ncut 服务器的 PowerShell 脚本
# 用法: .\sync_to_ncut.ps1

$REMOTE_USER = "ncut"
$REMOTE_HOST = "ncut"
$REMOTE_PATH = "/home/ncut/py_workspace/NIMBLE"
$LOCAL_PATH = "C:\CODE\WORKSPACE\PYTHON\NIMBLE"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "同步文件到 ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查是否安装了 scp
if (-not (Get-Command scp -ErrorAction SilentlyContinue)) {
    Write-Host "错误: 未找到 scp 命令。请安装 OpenSSH 客户端。" -ForegroundColor Red
    exit 1
}

# 需要同步的文件和目录
$ITEMS_TO_SYNC = @(
    # 新增的消融实验框架脚本
    "comprehensive_ablation_study.py",
    "run_comprehensive_ablation.py",
    "analyze_comprehensive_ablation.py",
    "simple_analyze_ablation.py",
    "clean_ablation_checkpoints.py",
    
    # 修改的核心文件
    "model\autoencoder_graphsage_denosing_ablation.py",
    "diy_train.py",
    "diy_eval.py",
    
    # 快速使用指南
    "ABLATION_QUICKSTART.md",
    "CHECKPOINT_PATH_FIX.md",
    
    # 消融实验结果目录（完整同步）
    "ablation_study_comprehensive"
)

Write-Host "将同步以下文件/目录:" -ForegroundColor Yellow
foreach ($item in $ITEMS_TO_SYNC) {
    Write-Host "  - $item"
}
Write-Host ""

$confirm = Read-Host "确认开始同步? (yes/no)"
if ($confirm -ne "yes") {
    Write-Host "已取消同步" -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "开始同步..." -ForegroundColor Green
Write-Host ""

$successCount = 0
$failCount = 0

foreach ($item in $ITEMS_TO_SYNC) {
    $localItem = Join-Path $LOCAL_PATH $item
    
    if (-not (Test-Path $localItem)) {
        Write-Host "[跳过] $item (不存在)" -ForegroundColor Yellow
        continue
    }
    
    Write-Host "[同步] $item ..." -ForegroundColor Cyan
    
    # 确定是文件还是目录
    if (Test-Path -Path $localItem -PathType Container) {
        # 目录 - 使用 scp -r
        $remoteDir = "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/"
        scp -r $localItem $remoteDir
    } else {
        # 文件 - 需要保持目录结构
        $relativePath = $item -replace '\\', '/'
        $remoteDir = Split-Path -Parent $relativePath
        if ($remoteDir) {
            # 先确保远程目录存在
            $createDirCmd = "ssh ${REMOTE_USER}@${REMOTE_HOST} 'mkdir -p ${REMOTE_PATH}/${remoteDir}'"
            Invoke-Expression $createDirCmd | Out-Null
            
            # 复制文件
            $remotePath = "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/${relativePath}"
        } else {
            $remotePath = "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/${relativePath}"
        }
        scp $localItem $remotePath
    }
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ 成功" -ForegroundColor Green
        $successCount++
    } else {
        Write-Host "  ✗ 失败" -ForegroundColor Red
        $failCount++
    }
    Write-Host ""
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "同步完成!" -ForegroundColor Green
Write-Host "成功: $successCount 项" -ForegroundColor Green
Write-Host "失败: $failCount 项" -ForegroundColor Red
Write-Host "========================================" -ForegroundColor Cyan
