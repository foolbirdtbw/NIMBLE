"""
消融实验：验证 GraphSAGE 和 Denoising 的有效性

实验设计：
1. 完整模型 (Full): GraphSAGE + Denoising
2. 无Denoising模型 (No Denoising): GraphSAGE only
3. 无GraphSAGE模型 (No GraphSAGE): 使用简单GCN替代 + Denoising
4. 基础模型 (Baseline): 简单GCN only (无GraphSAGE，无Denoising)

通过对比这4个模型的性能，证明：
- Denoising的有效性（对比1 vs 2）
- GraphSAGE的有效性（对比1 vs 3）
- 两者结合的优势（对比1 vs 4）
"""

import os
import time
import pickle
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.config import build_args
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from utils.utils import set_random_seed, create_optimizer
from torch.utils.data.sampler import SubsetRandomSampler
from dgl.dataloading import GraphDataLoader
from model.train import batch_level_train
import diy_eval as eval_module

warnings.filterwarnings('ignore')


class AblationStudy:
    """消融实验管理器"""
    
    # 实验配置
    ABLATION_VARIANTS = {
        'full': {
            'name': 'Full Model (GraphSAGE + Denoising)',
            'use_graphsage': True,
            'use_denoising': True,
            'description': '完整模型：使用GraphSAGE编码器和Denoising'
        },
        'no_denoising': {
            'name': 'No Denoising (GraphSAGE only)',
            'use_graphsage': True,
            'use_denoising': False,
            'description': '移除Denoising：仅使用GraphSAGE编码器'
        },
        'no_graphsage': {
            'name': 'No GraphSAGE (GCN + Denoising)',
            'use_graphsage': False,
            'use_denoising': True,
            'description': '移除GraphSAGE：使用简单GCN替代 + Denoising'
        },
        'baseline': {
            'name': 'Baseline (GCN only)',
            'use_graphsage': False,
            'use_denoising': False,
            'description': '基础模型：仅使用简单GCN'
        }
    }
    
    DEFAULT_DATASETS = ['trace']
    BASE_DIR_NAME = 'ablation_study'
    CHECKPOINTS_DIR_NAME = 'checkpoints'
    EVAL_METRICS_DIR_NAME = 'eval_metrics'
    MEMORY_UNIT_MB = 1024 ** 2

    def __init__(self, datasets: Optional[List[str]] = None, variants: Optional[List[str]] = None):
        """
        初始化消融实验
        
        Args:
            datasets: 数据集列表
            variants: 实验变体列表 (full, no_denoising, no_graphsage, baseline)
        """
        self.datasets = datasets or self.DEFAULT_DATASETS
        self.variants = variants or list(self.ABLATION_VARIANTS.keys())
        self.base_dir = os.path.join('.', self.BASE_DIR_NAME)
        self.variant_dirs = self._initialize_variant_directories()
        
        # 内存存储：results[dataset][variant] = dict
        self.results: Dict[str, Dict[str, Dict[str, Any]]] = {
            d: {v: {} for v in self.variants} for d in self.datasets
        }
        
        # 统计信息
        self.stats = {
            'total_experiments': len(self.datasets) * len(self.variants),
            'completed_experiments': 0,
            'failed_experiments': 0
        }

    def _initialize_variant_directories(self) -> Dict[str, Dict[str, str]]:
        """初始化变体目录结构"""
        variant_dirs = {}
        for variant in self.variants:
            variant_path = os.path.join(self.base_dir, variant)
            variant_dirs[variant] = {
                'checkpoints_dir': os.path.join(variant_path, self.CHECKPOINTS_DIR_NAME),
                'eval_metrics_dir': os.path.join(variant_path, self.EVAL_METRICS_DIR_NAME)
            }
            for dir_path in variant_dirs[variant].values():
                os.makedirs(dir_path, exist_ok=True)
        return variant_dirs

    def _checkpoint_path(self, dataset: str, variant: str) -> str:
        """获取检查点文件路径"""
        return os.path.join(
            self.variant_dirs[variant]['checkpoints_dir'],
            f"ablation_{variant}_{dataset}.pt"
        )

    def _get_metrics_csv_path(self, variant: str) -> str:
        """获取指标CSV文件路径"""
        return os.path.join(
            self.variant_dirs[variant]['eval_metrics_dir'],
            f"ablation_{variant}_metrics.csv"
        )

    def _append_or_write_csv(self, variant: str, row: Dict[str, Any]) -> None:
        """追加或更新CSV文件中的指标行"""
        csv_path = self._get_metrics_csv_path(variant)
        df_row = pd.DataFrame([row])
        
        if not os.path.exists(csv_path):
            df_row.to_csv(csv_path, index=False)
            return
        
        df = pd.read_csv(csv_path)
        dataset_name = row.get('dataset')
        mask = df['dataset'] == dataset_name
        
        if mask.any():
            idx = df.index[mask][0]
            for key, value in row.items():
                df.at[idx, key] = value
            df.to_csv(csv_path, index=False)
        else:
            df_row.to_csv(csv_path, mode='a', header=False, index=False)

    def _setup_training_args(self, dataset: str, variant: str) -> Any:
        """设置训练参数"""
        args = build_args()
        args.dataset = dataset
        
        # 根据变体设置参数
        variant_config = self.ABLATION_VARIANTS[variant]
        args.use_graphsage = variant_config['use_graphsage']
        args.use_denoising = variant_config['use_denoising']
        
        return args

    def _get_training_memory_usage(self) -> float:
        """获取训练内存使用量（MB）"""
        try:
            return torch.cuda.max_memory_allocated() / self.MEMORY_UNIT_MB
        except (RuntimeError, AttributeError):
            return float('nan')

    def _save_checkpoint(self, model: Any, ckpt_path: str) -> str:
        """保存模型检查点"""
        if model is None:
            return ''
        
        try:
            torch.save(model.state_dict(), ckpt_path)
            return ckpt_path
        except Exception as e:
            print(f"[ablation] 无法保存检查点: {e}")
            return ''

    def _train_model(self, dataset: str, variant: str) -> Dict[str, Any]:
        """
        训练单个模型变体
        
        Args:
            dataset: 数据集名称
            variant: 模型变体
            
        Returns:
            包含训练信息的字典
        """
        ckpt_path = self._checkpoint_path(dataset, variant)
        
        # 如果检查点已存在，跳过训练
        if os.path.exists(ckpt_path):
            print(f"[ablation] 检查点已存在，跳过训练: {ckpt_path}")
            return {
                'training_time': float('nan'),
                'training_memory_usage': float('nan'),
                'checkpoint_path': ckpt_path,
                'status': 'skipped'
            }
        
        # 执行训练
        args = self._setup_training_args(dataset, variant)
        variant_info = self.ABLATION_VARIANTS[variant]
        
        print(f"[ablation] 开始训练: {variant_info['name']} on {dataset}")
        print(f"           {variant_info['description']}")
        
        start_time = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
        except (RuntimeError, AttributeError):
            pass
        
        try:
            # 导入训练模块
            import diy_train as train_module
            model = train_module.main(args)
            training_time = time.time() - start_time
            training_memory = self._get_training_memory_usage()
            saved_ckpt = self._save_checkpoint(model, ckpt_path)
            
            self.stats['completed_experiments'] += 1
            
            return {
                'training_time': float(training_time),
                'training_memory_usage': float(training_memory),
                'checkpoint_path': saved_ckpt,
                'status': 'completed'
            }
        except Exception as e:
            print(f"[ablation] 训练失败: {e}")
            self.stats['failed_experiments'] += 1
            return {
                'training_time': float('nan'),
                'training_memory_usage': float('nan'),
                'checkpoint_path': '',
                'status': 'failed',
                'error': str(e)
            }

    def train_phase(self) -> None:
        """执行训练阶段"""
        print("\n" + "="*80)
        print("消融实验 - 训练阶段")
        print("="*80 + "\n")
        
        for dataset in self.datasets:
            print(f"\n[Dataset: {dataset}]")
            for variant in self.variants:
                train_info = self._train_model(dataset, variant)
                
                # 存储到内存并写入CSV
                self.results[dataset][variant] = train_info.copy()
                metrics_row = {
                    'dataset': dataset,
                    'variant': variant,
                    'variant_name': self.ABLATION_VARIANTS[variant]['name'],
                    'training_time': train_info.get('training_time', np.nan),
                    'training_memory_usage': train_info.get('training_memory_usage', np.nan),
                    'checkpoint_path': train_info.get('checkpoint_path', ''),
                    'status': train_info.get('status', 'unknown')
                }
                self._append_or_write_csv(variant, metrics_row)

    def _setup_eval_args(self, dataset: str, variant: str) -> Any:
        """设置评估参数"""
        args = build_args()
        args.dataset = dataset
        args.use_graphsage = self.ABLATION_VARIANTS[variant]['use_graphsage']
        args.use_denoising = self.ABLATION_VARIANTS[variant]['use_denoising']
        return args

    def _run_evaluation(self, args: Any, variant: str) -> Optional[Any]:
        """运行评估"""
        try:
            return eval_module.main(args, variant)
        except TypeError:
            return eval_module.main(args)
        except Exception as e:
            print(f"[ablation] 评估出错: {e}")
            return None

    def _normalize_eval_results(self, eval_ret: Any) -> Dict[str, Any]:
        """将评估结果标准化为字典格式"""
        if isinstance(eval_ret, dict):
            eval_info = eval_ret.copy()
            tp = eval_info.get('tp', 0)
            fp = eval_info.get('fp', 0)
            tn = eval_info.get('tn', 0)
            fn = eval_info.get('fn', 0)

            eval_info['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            eval_info['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            eval_info['f1'] = 2 * (eval_info['precision'] * eval_info['recall']) / (eval_info['precision'] + eval_info['recall']) if (eval_info['precision'] + eval_info['recall']) > 0 else 0
            eval_info['accuracy'] = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            eval_info['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0
            return eval_info
        
        if isinstance(eval_ret, (list, tuple)):
            eval_info = {}
            if len(eval_ret) >= 1:
                eval_info['auc'] = eval_ret[0]
            if len(eval_ret) >= 2:
                eval_info['std'] = eval_ret[1]
            if len(eval_ret) >= 3:
                confusion_matrix = eval_ret[2]
                if isinstance(confusion_matrix, (list, tuple)) and len(confusion_matrix) == 4:
                    eval_info.update({
                        'tp': confusion_matrix[0],
                        'fp': confusion_matrix[1],
                        'tn': confusion_matrix[2],
                        'fn': confusion_matrix[3]
                    })
            return eval_info
        
        return {'raw_return': eval_ret}

    def _format_metrics_row(self, dataset: str, variant: str, merged_results: Dict[str, Any]) -> Dict[str, Any]:
        """格式化指标行数据"""
        return {
            'dataset': dataset,
            'variant': variant,
            'variant_name': self.ABLATION_VARIANTS[variant]['name'],
            'training_time': merged_results.get('training_time', np.nan),
            'training_memory_usage': merged_results.get('training_memory_usage', np.nan),
            'auc': f"{merged_results.get('auc', np.nan):.6f}",
            'std': f"{merged_results.get('std', np.nan):.6f}",
            'tp': f"{merged_results.get('tp', np.nan):.2f}",
            'fp': f"{merged_results.get('fp', np.nan):.2f}",
            'tn': f"{merged_results.get('tn', np.nan):.2f}",
            'fn': f"{merged_results.get('fn', np.nan):.2f}",
            'precision': f"{merged_results.get('precision', np.nan):.6f}",
            'recall': f"{merged_results.get('recall', np.nan):.6f}",
            'f1': f"{merged_results.get('f1', np.nan):.6f}",
            'accuracy': f"{merged_results.get('accuracy', np.nan):.6f}",
            'fpr': f"{merged_results.get('fpr', np.nan):.6f}",
            'checkpoint_path': merged_results.get('checkpoint_path', '')
        }

    def eval_phase(self) -> None:
        """执行评估阶段"""
        print("\n" + "="*80)
        print("消融实验 - 评估阶段")
        print("="*80 + "\n")
        
        for dataset in self.datasets:
            print(f"\n[Dataset: {dataset}]")
            for variant in self.variants:
                print(f"[ablation] 评估: {self.ABLATION_VARIANTS[variant]['name']}")
                
                args = self._setup_eval_args(dataset, variant)
                eval_ret = self._run_evaluation(args, variant)
                eval_info = self._normalize_eval_results(eval_ret)
                
                # 合并评估结果
                merged = self.results[dataset][variant].copy()
                merged.update(eval_info)
                self.results[dataset][variant] = merged
                
                # 写入CSV
                metrics_row = self._format_metrics_row(dataset, variant, merged)
                self._append_or_write_csv(variant, metrics_row)

    def _create_comparison_dataframe(self) -> pd.DataFrame:
        """创建对比数据框"""
        rows = []
        for dataset in self.datasets:
            for variant in self.variants:
                entry = self.results[dataset].get(variant, {})
                rows.append({
                    'Dataset': dataset,
                    'Variant': variant,
                    'Model Name': self.ABLATION_VARIANTS[variant]['name'],
                    'AUC': entry.get('auc', np.nan),
                    'STD': entry.get('std', np.nan),
                    'Precision': entry.get('precision', np.nan),
                    'Recall': entry.get('recall', np.nan),
                    'F1': entry.get('f1', np.nan),
                    'Accuracy': entry.get('accuracy', np.nan),
                    'FPR': entry.get('fpr', np.nan),
                    'Training Time (s)': entry.get('training_time', np.nan),
                    'Training Memory (MB)': entry.get('training_memory_usage', np.nan),
                })
        return pd.DataFrame(rows)

    def _generate_analysis_report(self) -> str:
        """生成分析报告"""
        report = []
        report.append("\n" + "="*80)
        report.append("消融实验分析报告")
        report.append("="*80 + "\n")
        
        for dataset in self.datasets:
            report.append(f"\n【数据集: {dataset}】\n")
            
            # 获取各变体的AUC
            results_by_variant = {}
            for variant in self.variants:
                entry = self.results[dataset].get(variant, {})
                auc = entry.get('auc', np.nan)
                results_by_variant[variant] = {
                    'auc': auc,
                    'f1': entry.get('f1', np.nan),
                    'precision': entry.get('precision', np.nan),
                    'recall': entry.get('recall', np.nan),
                    'accuracy': entry.get('accuracy', np.nan),
                }
            
            # 排序
            sorted_results = sorted(results_by_variant.items(), 
                                   key=lambda x: x[1]['auc'], 
                                   reverse=True)
            
            # 性能排名
            report.append("性能排名 (按AUC):")
            for i, (variant, metrics) in enumerate(sorted_results, 1):
                variant_name = self.ABLATION_VARIANTS[variant]['name']
                report.append(f"  {i}. {variant_name}")
                report.append(f"     AUC: {metrics['auc']:.6f}, F1: {metrics['f1']:.6f}, "
                            f"Precision: {metrics['precision']:.6f}, Recall: {metrics['recall']:.6f}")
            
            # 关键对比分析
            report.append("\n关键对比分析:")
            
            full_auc = results_by_variant['full']['auc']
            no_denoising_auc = results_by_variant['no_denoising']['auc']
            no_graphsage_auc = results_by_variant['no_graphsage']['auc']
            baseline_auc = results_by_variant['baseline']['auc']
            
            # Denoising的贡献
            if not np.isnan(full_auc) and not np.isnan(no_denoising_auc):
                denoising_gain = ((full_auc - no_denoising_auc) / no_denoising_auc * 100) if no_denoising_auc != 0 else 0
                report.append(f"\n  1. Denoising的贡献:")
                report.append(f"     Full Model (GraphSAGE + Denoising): AUC = {full_auc:.6f}")
                report.append(f"     No Denoising (GraphSAGE only):     AUC = {no_denoising_auc:.6f}")
                report.append(f"     性能提升: {denoising_gain:+.2f}%")
                if denoising_gain > 0:
                    report.append(f"     ✓ Denoising 有效！")
                else:
                    report.append(f"     ✗ Denoising 无显著改进")
            
            # GraphSAGE的贡献
            if not np.isnan(full_auc) and not np.isnan(no_graphsage_auc):
                graphsage_gain = ((full_auc - no_graphsage_auc) / no_graphsage_auc * 100) if no_graphsage_auc != 0 else 0
                report.append(f"\n  2. GraphSAGE的贡献:")
                report.append(f"     Full Model (GraphSAGE + Denoising): AUC = {full_auc:.6f}")
                report.append(f"     No GraphSAGE (GCN + Denoising):     AUC = {no_graphsage_auc:.6f}")
                report.append(f"     性能提升: {graphsage_gain:+.2f}%")
                if graphsage_gain > 0:
                    report.append(f"     ✓ GraphSAGE 有效！")
                else:
                    report.append(f"     ✗ GraphSAGE 无显著改进")
            
            # 与基础模型的对比
            if not np.isnan(full_auc) and not np.isnan(baseline_auc):
                total_gain = ((full_auc - baseline_auc) / baseline_auc * 100) if baseline_auc != 0 else 0
                report.append(f"\n  3. 完整模型 vs 基础模型:")
                report.append(f"     Full Model (GraphSAGE + Denoising): AUC = {full_auc:.6f}")
                report.append(f"     Baseline (GCN only):                 AUC = {baseline_auc:.6f}")
                report.append(f"     总体性能提升: {total_gain:+.2f}%")
        
        report.append("\n" + "="*80 + "\n")
        return "\n".join(report)

    def save_results(self) -> Tuple[pd.DataFrame, str]:
        """
        保存所有结果并返回对比数据框和分析报告
        
        Returns:
            (对比数据框, 分析报告)
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 创建对比数据框
        comparison_df = self._create_comparison_dataframe()
        comparison_path = os.path.join(self.base_dir, f"ablation_comparison_{timestamp}.csv")
        comparison_df.to_csv(comparison_path, index=False)
        print(f"\n[ablation] 对比结果已保存: {comparison_path}")
        
        # 生成分析报告
        analysis_report = self._generate_analysis_report()
        report_path = os.path.join(self.base_dir, f"ablation_analysis_{timestamp}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(analysis_report)
        print(f"[ablation] 分析报告已保存: {report_path}")
        
        # 保存详细结果
        detailed_path = os.path.join(self.base_dir, f"ablation_detailed_{timestamp}.pkl")
        with open(detailed_path, 'wb') as f:
            pickle.dump(self.results, f)
        print(f"[ablation] 详细结果已保存: {detailed_path}")
        
        # 打印统计信息
        print(f"\n[ablation] 实验统计:")
        print(f"  总实验数: {self.stats['total_experiments']}")
        print(f"  完成数: {self.stats['completed_experiments']}")
        print(f"  失败数: {self.stats['failed_experiments']}")
        
        return comparison_df, analysis_report

    def run(self) -> Tuple[pd.DataFrame, str]:
        """
        运行完整的消融实验流程
        
        Returns:
            (对比数据框, 分析报告)
        """
        print("\n" + "="*80)
        print("GraphSAGE 和 Denoising 消融实验")
        print("="*80)
        print(f"\n实验配置:")
        print(f"  数据集: {self.datasets}")
        print(f"  变体: {self.variants}")
        print(f"  总实验数: {self.stats['total_experiments']}\n")
        
        self.train_phase()
        self.eval_phase()
        
        comparison_df, analysis_report = self.save_results()
        
        print(analysis_report)
        
        return comparison_df, analysis_report


if __name__ == "__main__":
    # 运行消融实验
    ablation = AblationStudy(
        datasets=['trace'],  # 可以添加更多数据集
        variants=['full', 'no_denoising', 'no_graphsage', 'baseline']
    )
    
    comparison_df, analysis_report = ablation.run()
    
    # 打印对比表格
    print("\n对比结果表:")
    print(comparison_df.to_string(index=False))

