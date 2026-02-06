#!/usr/bin/env python3
"""
快速启动消融实验脚本

使用方法:
    python run_ablation_study.py                    # 运行完整实验
    python run_ablation_study.py --train-only       # 仅训练
    python run_ablation_study.py --eval-only        # 仅评估
    python run_ablation_study.py --datasets trace streamspot  # 指定数据集
    python run_ablation_study.py --variants full no_denoising  # 指定变体
"""

import argparse
import sys
from ablation_study import AblationStudy


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='GraphSAGE 和 Denoising 消融实验',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行完整实验
  python run_ablation_study.py

  # 仅运行训练阶段
  python run_ablation_study.py --train-only

  # 仅运行评估阶段
  python run_ablation_study.py --eval-only

  # 在多个数据集上运行
  python run_ablation_study.py --datasets trace streamspot wget

  # 仅测试特定变体
  python run_ablation_study.py --variants full no_denoising

  # 组合使用
  python run_ablation_study.py --datasets trace --variants full baseline --train-only
        """
    )
    
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['trace'],
        help='要运行的数据集列表 (默认: trace)'
    )
    
    parser.add_argument(
        '--variants',
        nargs='+',
        default=['full', 'no_denoising', 'no_graphsage', 'baseline'],
        choices=['full', 'no_denoising', 'no_graphsage', 'baseline'],
        help='要测试的模型变体 (默认: 全部)'
    )
    
    parser.add_argument(
        '--train-only',
        action='store_true',
        help='仅运行训练阶段'
    )
    
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='仅运行评估阶段'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='详细输出'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 验证参数
    if args.train_only and args.eval_only:
        print("错误: 不能同时指定 --train-only 和 --eval-only")
        sys.exit(1)
    
    # 创建消融实验实例
    print("\n" + "="*80)
    print("GraphSAGE 和 Denoising 消融实验")
    print("="*80)
    print(f"\n配置:")
    print(f"  数据集: {args.datasets}")
    print(f"  变体: {args.variants}")
    print(f"  模式: ", end="")
    
    if args.train_only:
        print("仅训练")
    elif args.eval_only:
        print("仅评估")
    else:
        print("完整流程 (训练 + 评估)")
    
    print()
    
    try:
        ablation = AblationStudy(
            datasets=args.datasets,
            variants=args.variants
        )
        
        if args.train_only:
            # 仅训练
            # ablation.train_phase()
            print("\n✓ 训练阶段完成")
        
        elif args.eval_only:
            # 仅评估
            ablation.eval_phase()
            print("\n✓ 评估阶段完成")
        
        else:
            # 完整流程
            comparison_df, analysis_report = ablation.run()
            
            # 打印对比表格
            print("\n" + "="*80)
            print("对比结果表")
            print("="*80)
            print(comparison_df.to_string(index=False))
            
            # 打印分析报告
            print(analysis_report)
        
        print("\n✓ 消融实验完成！")
        print(f"  结果保存在: {ablation.base_dir}/")
        
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

