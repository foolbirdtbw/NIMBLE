"""
简化版消融实验结果分析脚本（无需matplotlib/seaborn）

功能：
1. 读取消融实验结果
2. 生成对比表格和LaTeX表格
3. 输出统计摘要
"""

import os
import argparse
import pandas as pd
import numpy as np
from typing import List


class SimpleAblationAnalyzer:
    """简化版消融实验结果分析器"""
    
    def __init__(self, base_dir: str = './ablation_study_comprehensive'):
        self.base_dir = base_dir
        self.dimensions = []
        self.results = {}
    
    def load_results(self, dimensions: List[str] = None):
        """加载指定维度的消融实验结果"""
        print(f"\nLoading results from {self.base_dir}")
        print("=" * 80)
        
        # 如果未指定维度，加载所有维度
        if dimensions is None:
            dimensions = []
            for item in os.listdir(self.base_dir):
                item_path = os.path.join(self.base_dir, item)
                if os.path.isdir(item_path):
                    csv_name = f"{item}_metrics.csv"
                    if os.path.exists(os.path.join(item_path, csv_name)):
                        dimensions.append(item)
        
        # 加载每个维度的数据
        for dim in dimensions:
            csv_path = os.path.join(self.base_dir, dim, f"{dim}_metrics.csv")
            if os.path.exists(csv_path):
                self.dimensions.append(dim)
                self.results[dim] = pd.read_csv(csv_path)
                print(f"✓ Loaded {dim}: {len(self.results[dim])} experiments")
            else:
                print(f"✗ Warning: {dim} not found at {csv_path}")
        
        if not self.dimensions:
            raise ValueError(f"No results found in {self.base_dir}")
        
        print("=" * 80)
        return self.results
    
    def print_comparison_table(self, dimension: str, metric: str = 'auc'):
        """打印对比表格"""
        if dimension not in self.results:
            print(f"Error: Dimension {dimension} not found")
            return
        
        df = self.results[dimension]
        
        print(f"\n{'=' * 80}")
        print(f"Dimension: {dimension.replace('_', ' ').title()}")
        print(f"{'=' * 80}\n")
        
        # 按metric排序
        df_sorted = df.sort_values(by=metric, ascending=False)
        
        # 打印表格
        print(f"Comparison Table (sorted by {metric.upper()}):\n")
        
        # 选择要显示的列
        display_cols = ['description', 'dataset', metric]
        if 'f1' in df.columns:
            display_cols.append('f1')
        if 'precision' in df.columns:
            display_cols.append('precision')
        if 'recall' in df.columns:
            display_cols.append('recall')
        
        # 格式化输出
        print(df_sorted[display_cols].to_string(index=False))
        
        # 统计信息
        print(f"\n{'─' * 80}")
        print("Statistics:")
        if metric in df.columns:
            print(f"  Best {metric.upper()}: {df[metric].max():.6f}")
            print(f"  Worst {metric.upper()}: {df[metric].min():.6f}")
            print(f"  Mean {metric.upper()}: {df[metric].mean():.6f}")
            print(f"  Std {metric.upper()}: {df[metric].std():.6f}")
    
    def generate_latex_table(self, dimension: str, metric: str = 'auc', 
                            output_file: str = None) -> str:
        """生成LaTeX格式的表格"""
        if dimension not in self.results:
            return ""
        
        df = self.results[dimension]
        df_sorted = df.sort_values(by=metric, ascending=False)
        
        latex = []
        latex.append("\\begin{table}[htbp]")
        latex.append("  \\centering")
        latex.append(f"  \\caption{{Ablation Study: {dimension.replace('_', ' ').title()}}}")
        latex.append(f"  \\label{{tab:ablation_{dimension}}}")
        
        # 确定要显示的列
        display_cols = [metric]
        if 'f1' in df.columns:
            display_cols.append('f1')
        if 'precision' in df.columns:
            display_cols.append('precision')
        if 'recall' in df.columns:
            display_cols.append('recall')
        
        # 表格头
        latex.append("  \\begin{tabular}{ll" + "c" * len(display_cols) + "}")
        latex.append("    \\toprule")
        
        headers = ['Dataset', 'Variant'] + [col.upper() for col in display_cols]
        latex.append("    " + " & ".join(headers) + " \\\\")
        latex.append("    \\midrule")
        
        # 数据行
        for _, row in df_sorted.iterrows():
            values = [row.get('dataset', 'N/A'), row['description']]
            for col in display_cols:
                val = row.get(col, np.nan)
                if isinstance(val, (int, float)) and not np.isnan(val):
                    values.append(f"{val:.4f}")
                else:
                    values.append("N/A")
            latex.append("    " + " & ".join(values) + " \\\\")
        
        latex.append("    \\bottomrule")
        latex.append("  \\end{tabular}")
        latex.append("\\end{table}")
        
        latex_str = "\n".join(latex)
        
        # 保存到文件
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(latex_str)
            print(f"\n✓ LaTeX table saved: {output_file}")
        
        return latex_str
    
    def analyze_combined(self, dimensions: List[str], metric: str = 'auc'):
        """综合分析多个维度"""
        print(f"\n{'=' * 80}")
        print(f"Combined Analysis: {', '.join([d.replace('_', ' ').title() for d in dimensions])}")
        print(f"{'=' * 80}\n")
        
        # 为每个维度打印对比表
        for dim in dimensions:
            if dim in self.results:
                self.print_comparison_table(dim, metric)
                print()
        
        # 生成综合LaTeX表格
        latex_dir = os.path.join(self.base_dir, 'latex_tables_combined')
        os.makedirs(latex_dir, exist_ok=True)
        
        for dim in dimensions:
            if dim in self.results:
                latex_file = os.path.join(latex_dir, f'{dim}_table.tex')
                self.generate_latex_table(dim, metric, latex_file)
        
        # 生成综合CSV
        combined_rows = []
        for dim in dimensions:
            if dim in self.results:
                df = self.results[dim]
                for _, row in df.iterrows():
                    combined_rows.append({
                        'dimension': dim,
                        'dataset': row.get('dataset', 'N/A'),
                        'variant': row['variant'],
                        'description': row['description'],
                        'auc': row.get('auc', np.nan),
                        'f1': row.get('f1', np.nan),
                        'precision': row.get('precision', np.nan),
                        'recall': row.get('recall', np.nan),
                    })
        
        combined_df = pd.DataFrame(combined_rows)
        combined_csv = os.path.join(self.base_dir, 'combined_analysis.csv')
        combined_df.to_csv(combined_csv, index=False)
        print(f"\n✓ Combined CSV saved: {combined_csv}")
        
        # 打印最佳结果汇总
        print(f"\n{'=' * 80}")
        print("Best Results Summary")
        print(f"{'=' * 80}\n")
        
        for dim in dimensions:
            if dim in self.results and metric in self.results[dim].columns:
                df = self.results[dim]
                # 按数据集分组找最佳
                if 'dataset' in df.columns:
                    for dataset, group in df.groupby('dataset'):
                        best_idx = group[metric].idxmax()
                        best = df.loc[best_idx]
                        print(f"{dim.replace('_', ' ').title()} ({dataset}):")
                        print(f"  Best: {best['description']}")
                        print(f"  {metric.upper()}: {best.get(metric, 'N/A'):.6f}")
                        if 'f1' in best:
                            print(f"  F1: {best.get('f1', 'N/A'):.6f}")
                        print()


def main():
    parser = argparse.ArgumentParser(description='分析综合消融实验结果（简化版）')
    
    parser.add_argument(
        '--base-dir',
        type=str,
        default='./ablation_study_comprehensive',
        help='消融实验结果目录'
    )
    
    parser.add_argument(
        '--dimension',
        nargs='+',
        default=None,
        help='要分析的维度（可指定多个）'
    )
    
    parser.add_argument(
        '--metric',
        type=str,
        default='auc',
        choices=['auc', 'f1', 'precision', 'recall', 'accuracy'],
        help='主要对比指标'
    )
    
    args = parser.parse_args()
    
    analyzer = SimpleAblationAnalyzer(args.base_dir)
    
    # 加载结果
    analyzer.load_results(args.dimension)
    
    if len(analyzer.dimensions) == 1:
        # 单个维度分析
        dim = analyzer.dimensions[0]
        analyzer.print_comparison_table(dim, args.metric)
        
        # 生成LaTeX表格
        print(f"\n{'=' * 80}")
        print("LaTeX Table:")
        print(f"{'=' * 80}\n")
        latex = analyzer.generate_latex_table(dim, args.metric)
        print(latex)
    else:
        # 多维度综合分析
        analyzer.analyze_combined(analyzer.dimensions, args.metric)
    
    print(f"\n{'=' * 80}")
    print("✓ Analysis completed!")
    print(f"{'=' * 80}\n")


if __name__ == '__main__':
    main()
