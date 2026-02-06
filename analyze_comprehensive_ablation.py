"""
综合消融实验结果分析脚本

功能：
1. 读取所有消融实验结果
2. 生成对比表格和图表
3. 输出LaTeX格式的表格（用于论文）
4. 生成可视化图表
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any


class AblationAnalyzer:
    """消融实验结果分析器"""
    
    def __init__(self, base_dir: str = './ablation_study_comprehensive'):
        self.base_dir = base_dir
        self.dimensions = []
        self.results = {}
        
        # 设置绘图样式
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10
    
    def load_results(self):
        """加载所有消融实验结果"""
        print(f"Loading results from {self.base_dir}")
        
        # 检测所有维度
        for item in os.listdir(self.base_dir):
            item_path = os.path.join(self.base_dir, item)
            if os.path.isdir(item_path):
                csv_path = os.path.join(item_path, f"{item}_metrics.csv")
                if os.path.exists(csv_path):
                    self.dimensions.append(item)
                    self.results[item] = pd.read_csv(csv_path)
                    print(f"  Loaded {item}: {len(self.results[item])} experiments")
        
        if not self.dimensions:
            raise ValueError(f"No results found in {self.base_dir}")
        
        return self.results
    
    def generate_comparison_table(self, dimension: str, metric: str = 'auc') -> pd.DataFrame:
        """生成对比表格"""
        if dimension not in self.results:
            raise ValueError(f"Dimension {dimension} not found")
        
        df = self.results[dimension]
        
        # 选择需要的列
        columns = ['variant', 'description', metric]
        if 'f1' in df.columns:
            columns.append('f1')
        if 'precision' in df.columns:
            columns.append('precision')
        if 'recall' in df.columns:
            columns.append('recall')
        
        # 创建对比表
        table = df[columns].copy()
        
        # 按metric排序
        table = table.sort_values(by=metric, ascending=False)
        
        return table
    
    def generate_latex_table(self, dimension: str, metric: str = 'auc') -> str:
        """生成LaTeX格式的表格"""
        table = self.generate_comparison_table(dimension, metric)
        
        latex = []
        latex.append("\\begin{table}[htbp]")
        latex.append("  \\centering")
        latex.append(f"  \\caption{{Ablation Study: {dimension.replace('_', ' ').title()}}}")
        latex.append(f"  \\label{{tab:ablation_{dimension}}}")
        latex.append("  \\begin{tabular}{l" + "c" * (len(table.columns) - 2) + "}")
        latex.append("    \\toprule")
        
        # 表头
        headers = ['Variant'] + [col.upper() for col in table.columns[2:]]
        latex.append("    " + " & ".join(headers) + " \\\\")
        latex.append("    \\midrule")
        
        # 数据行
        for _, row in table.iterrows():
            values = [row['description']]
            for col in table.columns[2:]:
                val = row[col]
                if isinstance(val, (int, float)) and not np.isnan(val):
                    values.append(f"{val:.4f}")
                else:
                    values.append("N/A")
            latex.append("    " + " & ".join(values) + " \\\\")
        
        latex.append("    \\bottomrule")
        latex.append("  \\end{tabular}")
        latex.append("\\end{table}")
        
        return "\n".join(latex)
    
    def plot_comparison(self, dimension: str, metrics: List[str] = ['auc', 'f1'], 
                       save_path: str = None):
        """绘制对比图表"""
        if dimension not in self.results:
            raise ValueError(f"Dimension {dimension} not found")
        
        df = self.results[dimension]
        
        # 创建子图
        fig, axes = plt.subplots(1, len(metrics), figsize=(6*len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metrics):
            if metric not in df.columns:
                continue
            
            ax = axes[idx]
            
            # 按metric排序
            df_sorted = df.sort_values(by=metric, ascending=False)
            
            # 绘制柱状图
            bars = ax.bar(range(len(df_sorted)), df_sorted[metric], color='steelblue', alpha=0.7)
            
            # 添加数值标签
            for i, (bar, val) in enumerate(zip(bars, df_sorted[metric])):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{val:.4f}', ha='center', va='bottom', fontsize=9)
            
            ax.set_xlabel('Variant', fontsize=11)
            ax.set_ylabel(metric.upper(), fontsize=11)
            ax.set_title(f'{dimension.replace("_", " ").title()} - {metric.upper()}', fontsize=12)
            ax.set_xticks(range(len(df_sorted)))
            ax.set_xticklabels(df_sorted['description'], rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Plot saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_all_dimensions(self, metrics: List[str] = ['auc', 'f1']):
        """绘制所有维度的对比图"""
        output_dir = os.path.join(self.base_dir, 'plots')
        os.makedirs(output_dir, exist_ok=True)
        
        for dimension in self.dimensions:
            for metric in metrics:
                if metric in self.results[dimension].columns:
                    save_path = os.path.join(output_dir, f'{dimension}_{metric}.png')
                    self.plot_comparison(dimension, [metric], save_path)
    
    def generate_summary_table(self) -> pd.DataFrame:
        """生成所有维度的汇总表"""
        summary_rows = []
        
        for dimension in self.dimensions:
            df = self.results[dimension]
            
            for _, row in df.iterrows():
                summary_row = {
                    'dimension': dimension,
                    'variant': row['variant'],
                    'description': row['description'],
                    'auc': row.get('auc', np.nan),
                    'f1': row.get('f1', np.nan),
                    'precision': row.get('precision', np.nan),
                    'recall': row.get('recall', np.nan),
                }
                summary_rows.append(summary_row)
        
        return pd.DataFrame(summary_rows)
    
    def analyze_all(self):
        """完整分析流程"""
        print("\n" + "="*80)
        print("Comprehensive Ablation Analysis")
        print("="*80 + "\n")
        
        # 加载结果
        self.load_results()
        
        # 生成汇总表
        print("\nGenerating summary table...")
        summary = self.generate_summary_table()
        summary_path = os.path.join(self.base_dir, 'summary_table.csv')
        summary.to_csv(summary_path, index=False)
        print(f"  Summary table saved: {summary_path}")
        
        # 为每个维度生成LaTeX表格
        print("\nGenerating LaTeX tables...")
        latex_dir = os.path.join(self.base_dir, 'latex_tables')
        os.makedirs(latex_dir, exist_ok=True)
        
        for dimension in self.dimensions:
            latex_table = self.generate_latex_table(dimension)
            latex_path = os.path.join(latex_dir, f'{dimension}_table.tex')
            with open(latex_path, 'w', encoding='utf-8') as f:
                f.write(latex_table)
            print(f"  LaTeX table saved: {latex_path}")
        
        # 生成所有图表
        print("\nGenerating plots...")
        self.plot_all_dimensions(['auc', 'f1'])
        
        # 打印每个维度的最佳结果
        print("\n" + "="*80)
        print("Best Results per Dimension")
        print("="*80 + "\n")
        
        for dimension in self.dimensions:
            df = self.results[dimension]
            if 'auc' in df.columns:
                best_idx = df['auc'].idxmax()
                best = df.loc[best_idx]
                print(f"{dimension.replace('_', ' ').title()}:")
                print(f"  Best: {best['description']}")
                print(f"  AUC: {best.get('auc', 'N/A'):.6f}")
                print(f"  F1: {best.get('f1', 'N/A'):.6f}")
                print()
        
        print("\n✓ Analysis completed!")
        print(f"  All results saved to: {self.base_dir}/")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='分析综合消融实验结果')
    
    parser.add_argument(
        '--base-dir',
        type=str,
        default='./ablation_study_comprehensive',
        help='消融实验结果目录 (默认: ./ablation_study_comprehensive)'
    )
    
    parser.add_argument(
        '--dimension',
        type=str,
        default=None,
        help='仅分析指定维度'
    )
    
    parser.add_argument(
        '--metric',
        type=str,
        default='auc',
        choices=['auc', 'f1', 'precision', 'recall', 'accuracy'],
        help='主要对比指标 (默认: auc)'
    )
    
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='不生成图表'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    analyzer = AblationAnalyzer(args.base_dir)
    
    if args.dimension:
        # 仅分析特定维度
        analyzer.load_results()
        
        if args.dimension not in analyzer.dimensions:
            print(f"Error: Dimension '{args.dimension}' not found")
            print(f"Available dimensions: {analyzer.dimensions}")
            return
        
        print(f"\nAnalyzing dimension: {args.dimension}")
        
        # 生成对比表
        table = analyzer.generate_comparison_table(args.dimension, args.metric)
        print(f"\nComparison Table ({args.metric.upper()}):")
        print(table.to_string(index=False))
        
        # 生成LaTeX表格
        latex_table = analyzer.generate_latex_table(args.dimension, args.metric)
        print(f"\nLaTeX Table:")
        print(latex_table)
        
        # 生成图表
        if not args.no_plots:
            analyzer.plot_comparison(args.dimension, [args.metric, 'f1'])
    else:
        # 完整分析
        analyzer.analyze_all()


if __name__ == '__main__':
    main()
