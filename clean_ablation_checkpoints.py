#!/usr/bin/env python3
"""
清理旧检查点脚本

由于基线配置更改，需要清理旧的不兼容检查点
"""

import os
import shutil

def clean_checkpoints():
    """删除所有comprehensive ablation检查点"""
    base_dir = './ablation_study_comprehensive'
    
    if not os.path.exists(base_dir):
        print("没有找到检查点目录")
        return
    
    deleted = 0
    for root, dirs, files in os.walk(base_dir):
        if 'checkpoints' in root:
            for file in files:
                if file.endswith('.pt'):
                    file_path = os.path.join(root, file)
                    os.remove(file_path)
                    print(f"已删除: {file_path}")
                    deleted += 1
    
    print(f"\n总共删除了 {deleted} 个检查点文件")
    print("现在可以重新运行消融实验了")

if __name__ == "__main__":
    import sys
    
    response = input("确认要删除所有comprehensive ablation检查点吗？(yes/no): ")
    if response.lower() == 'yes':
        clean_checkpoints()
    else:
        print("已取消")
        sys.exit(0)
