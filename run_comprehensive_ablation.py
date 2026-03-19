#!/usr/bin/env python3
"""
综合消融实验运行脚本

使用方法:
    python run_comprehensive_ablation.py                                    # 运行所有消融实验
    python run_comprehensive_ablation.py --dataset trace                    # 指定数据集
    python run_comprehensive_ablation.py --ablation aggregator              # 仅运行聚合器消融
    python run_comprehensive_ablation.py --ablation aggregator layers       # 运行多个维度
    python run_comprehensive_ablation.py --aggregators mean max             # 指定聚合器类型
    python run_comprehensive_ablation.py --layer-range 1 2 3                # 指定层数范围
"""

import argparse
import sys
from comprehensive_ablation_study import ComprehensiveAblationStudy


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='综合消融实验：多维度验证模型组件的有效性',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行所有消融实验
  python run_comprehensive_ablation.py --dataset trace

  # 仅运行聚合器对比
  python run_comprehensive_ablation.py --dataset trace --ablation aggregator

  # 运行多个消融维度
  python run_comprehensive_ablation.py --dataset trace --ablation aggregator layers

  # 指定聚合器类型
  python run_comprehensive_ablation.py --dataset trace --ablation aggregator --aggregators mean max

  # 指定层数范围
  python run_comprehensive_ablation.py --dataset trace --ablation layers --layer-range 1 2 3

  # 仅运行边重建和表示模式消融
  python run_comprehensive_ablation.py --dataset trace --ablation edge_recon representation
        """
    )
    
    parser.add_argument(
        '--dataset',
        nargs='+',
        default=['wget', 'streamspot'],
        choices=['trace', 'streamspot', 'wget'],
        help='要运行的数据集，可指定多个 (默认: wget streamspot)'
    )
    
    parser.add_argument(
        '--ablation',
        nargs='+',
        default=['aggregator', 'layers', 'edge_recon', 'representation'],
        choices=['aggregator', 'layers', 'edge_recon', 'representation'],
        help='要运行的消融维度 (默认: 全部)'
    )
    
    # 聚合器选项
    parser.add_argument(
        '--aggregators',
        nargs='+',
        default=['mean', 'max', 'sum'],
        choices=['mean', 'max', 'sum'],
        help='聚合器类型 (默认: mean max sum)'
    )
    
    # 层数选项
    parser.add_argument(
        '--layer-range',
        nargs='+',
        type=int,
        default=[1, 2, 3, 4],
        help='层数范围 (默认: 1 2 3 4)'
    )
    
    # 基线配置
    parser.add_argument(
        '--baseline-layers',
        type=int,
        default=2,
        help='基线配置的层数 (默认: 2)'
    )
    
    parser.add_argument(
        '--baseline-aggregator',
        type=str,
        default='mean',
        choices=['mean', 'max', 'sum'],
        help='基线配置的聚合器 (默认: mean)'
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
    
    print(f"\n{'='*80}")
    print("综合消融实验")
    print(f"{'='*80}")
    print(f"\n配置:")
    print(f"  数据集: {args.dataset}")
    print(f"  消融维度: {args.ablation}")
    
    # 构建基线配置
    baseline_config = {
        'num_layers': args.baseline_layers,
        'aggregator': args.baseline_aggregator,
        'use_edge_recon': True,
        'graphsage_rep_mode': 'concat',
        'use_graphsage': True,
        'use_denoising': True,
    }
    
    print(f"  基线配置: {baseline_config}")
    print()
    
    try:
        # 创建消融实验实例
        study = ComprehensiveAblationStudy(
            datasets=args.dataset,  # 现在已经是列表了
            ablation_dimensions=args.ablation,
            baseline_config=baseline_config
        )
        
        # 根据命令行参数自定义消融变体
        if 'aggregator' in args.ablation:
            # 只保留指定的聚合器
            aggregator_variants = {}
            for agg in args.aggregators:
                variant_name = agg
                aggregator_variants[variant_name] = {
                    'aggregator': agg,
                    'description': f'{agg.capitalize()} aggregator'
                }
            study.ABLATION_DIMENSIONS['aggregator']['variants'] = aggregator_variants
        
        if 'layers' in args.ablation:
            # 只保留指定的层数
            layer_variants = {}
            for num_layers in args.layer_range:
                variant_name = f'layer_{num_layers}'
                layer_variants[variant_name] = {
                    'num_layers': num_layers,
                    'description': f'{num_layers} layer{"s" if num_layers > 1 else ""}'
                }
            study.ABLATION_DIMENSIONS['layers']['variants'] = layer_variants
        
        # 重新计算总实验数
        study.stats['total_experiments'] = 0
        for dim in study.ablation_dimensions:
            variants = study.ABLATION_DIMENSIONS[dim]['variants']
            study.stats['total_experiments'] += len(variants) * len(study.datasets)
        
        # 运行实验
        study.run_all()
        
        print("\n✓ 综合消融实验完成！")
        print(f"  结果保存在: {study.base_dir}/")
        
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
