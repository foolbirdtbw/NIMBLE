"""
综合消融实验：多维度验证模型组件的有效性

实验维度：
1. 聚合器对比 (mean/max/sum)
2. 层数对比 (1-4层)
3. 边重建作用 (有/无边重建损失)
4. 表示模式对比 (concat所有层 vs 仅最后一层)
"""

import os
import time
import pickle
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import torch
import numpy as np
import pandas as pd

from utils.config import build_args
from ablation_study import AblationStudy
import diy_train as train_module
import diy_eval as eval_module

warnings.filterwarnings('ignore')


class ComprehensiveAblationStudy:
    """综合消融实验管理器"""
    
    # 消融维度配置
    ABLATION_DIMENSIONS = {
        'aggregator': {
            'name': 'Aggregator Comparison',
            'variants': {
                'mean': {'aggregator': 'mean', 'description': 'Mean aggregator'},
                'max': {'aggregator': 'max', 'description': 'Max aggregator'},
                'sum': {'aggregator': 'sum', 'description': 'Sum aggregator'},
            }
        },
        'layers': {
            'name': 'Layer Number Comparison',
            'variants': {
                'layer_1': {'num_layers': 1, 'description': '1 layer'},
                'layer_2': {'num_layers': 2, 'description': '2 layers'},
                'layer_3': {'num_layers': 3, 'description': '3 layers'},
                'layer_4': {'num_layers': 4, 'description': '4 layers'},
            }
        },
        'edge_recon': {
            'name': 'Edge Reconstruction Ablation',
            'variants': {
                'with_edge_recon': {'use_edge_recon': True, 'description': 'With edge reconstruction'},
                'without_edge_recon': {'use_edge_recon': False, 'description': 'Without edge reconstruction'},
            }
        },
        'representation': {
            'name': 'Representation Mode Comparison',
            'variants': {
                'concat': {'graphsage_rep_mode': 'concat', 'description': 'Concat all layers'},
                'last': {'graphsage_rep_mode': 'last', 'description': 'Last layer only'},
            }
        }
    }
    
    DEFAULT_DATASETS = ['trace']
    BASE_DIR_NAME = 'ablation_study_comprehensive'
    
    def __init__(self, datasets: Optional[List[str]] = None, 
                 ablation_dimensions: Optional[List[str]] = None,
                 baseline_config: Optional[Dict[str, Any]] = None):
        """
        初始化综合消融实验
        
        Args:
            datasets: 数据集列表
            ablation_dimensions: 要运行的消融维度列表 (aggregator, layers, edge_recon, representation)
            baseline_config: 基线配置，未指定时使用默认值
        """
        self.datasets = datasets or self.DEFAULT_DATASETS
        self.ablation_dimensions = ablation_dimensions or list(self.ABLATION_DIMENSIONS.keys())
        
        # 基线配置（所有消融实验的默认参数）
        self.baseline_config = baseline_config or {
            'num_layers': 2,
            'aggregator': 'mean',
            'use_edge_recon': True,
            'graphsage_rep_mode': 'concat',
            'use_graphsage': True,
            'use_denoising': True,
        }
        
        self.base_dir = os.path.join('.', self.BASE_DIR_NAME)
        os.makedirs(self.base_dir, exist_ok=True)
        
        # 为每个维度创建目录
        self.dimension_dirs = {}
        for dim in self.ablation_dimensions:
            dim_path = os.path.join(self.base_dir, dim)
            os.makedirs(dim_path, exist_ok=True)
            self.dimension_dirs[dim] = dim_path
        
        # 结果存储
        self.results: Dict[str, Dict[str, Dict[str, Any]]] = {
            dim: {} for dim in self.ablation_dimensions
        }
        
        # 统计信息
        self.stats = {
            'total_experiments': 0,
            'completed_experiments': 0,
            'failed_experiments': 0
        }
        
        # 计算总实验数
        for dim in self.ablation_dimensions:
            variants = self.ABLATION_DIMENSIONS[dim]['variants']
            self.stats['total_experiments'] += len(variants) * len(self.datasets)
    
    def _get_checkpoint_path(self, dimension: str, variant: str, dataset: str) -> str:
        """获取检查点文件路径"""
        checkpoints_dir = os.path.join(self.dimension_dirs[dimension], 'checkpoints')
        os.makedirs(checkpoints_dir, exist_ok=True)
        return os.path.join(checkpoints_dir, f"{dimension}_{variant}_{dataset}.pt")
    
    def _get_metrics_csv_path(self, dimension: str) -> str:
        """获取指标CSV文件路径"""
        return os.path.join(self.dimension_dirs[dimension], f"{dimension}_metrics.csv")
    
    def _setup_training_args(self, dimension: str, variant: str, dataset: str) -> Any:
        """设置训练参数"""
        args = build_args()
        args.dataset = dataset
        
        # 应用基线配置
        for key, value in self.baseline_config.items():
            setattr(args, key, value)
        
        # 应用当前变体的特定配置
        variant_config = self.ABLATION_DIMENSIONS[dimension]['variants'][variant]
        for key, value in variant_config.items():
            if key != 'description':
                setattr(args, key, value)
        
        return args
    
    def _train_model(self, dimension: str, variant: str, dataset: str) -> Dict[str, Any]:
        """
        训练单个模型变体
        
        Args:
            dimension: 消融维度
            variant: 变体名称
            dataset: 数据集名称
            
        Returns:
            包含训练信息的字典
        """
        ckpt_path = self._get_checkpoint_path(dimension, variant, dataset)
        
        # 如果检查点已存在，跳过训练
        if os.path.exists(ckpt_path):
            print(f"[ablation] Checkpoint exists, skipping: {ckpt_path}")
            return {
                'training_time': float('nan'),
                'training_memory_usage': float('nan'),
                'checkpoint_path': ckpt_path,
                'status': 'skipped'
            }
        
        # 执行训练
        args = self._setup_training_args(dimension, variant, dataset)
        variant_info = self.ABLATION_DIMENSIONS[dimension]['variants'][variant]
        
        print(f"\n[ablation] Training: {dimension} - {variant} on {dataset}")
        print(f"           {variant_info['description']}")
        
        start_time = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
        except (RuntimeError, AttributeError):
            pass
        
        try:
            model = train_module.main(args)
            training_time = time.time() - start_time
            
            try:
                training_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
            except (RuntimeError, AttributeError):
                training_memory = float('nan')
            
            # 保存检查点
            if model is not None:
                torch.save(model.state_dict(), ckpt_path)
                saved_ckpt = ckpt_path
            else:
                saved_ckpt = ''
            
            self.stats['completed_experiments'] += 1
            
            return {
                'training_time': float(training_time),
                'training_memory_usage': float(training_memory),
                'checkpoint_path': saved_ckpt,
                'status': 'completed'
            }
        except Exception as e:
            print(f"[ablation] Training failed: {e}")
            self.stats['failed_experiments'] += 1
            return {
                'training_time': float('nan'),
                'training_memory_usage': float('nan'),
                'checkpoint_path': '',
                'status': 'failed',
                'error': str(e)
            }
    

    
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
    
    def _evaluate_model(self, dimension: str, variant: str, dataset: str) -> Dict[str, Any]:
        """评估单个模型变体"""
        args = self._setup_training_args(dimension, variant, dataset)
        ckpt_path = self._get_checkpoint_path(dimension, variant, dataset)
        
        print(f"[ablation] Evaluating: {dimension} - {variant} on {dataset}")
        print(f"[ablation] Using checkpoint: {ckpt_path}")
        
        # 直接传递检查点路径给评估函数
        try:
            eval_ret = eval_module.main(args, method_name=None, checkpoint_path=ckpt_path)
        except TypeError:
            # 回退到旧的调用方式
            eval_ret = eval_module.main(args)
        except Exception as e:
            print(f"[ablation] Evaluation error: {e}")
            eval_ret = None
        
        eval_info = self._normalize_eval_results(eval_ret)
        
        return eval_info
    
    def _save_dimension_results(self, dimension: str, dataset: str):
        """保存单个维度的结果到CSV"""
        csv_path = self._get_metrics_csv_path(dimension)
        
        rows = []
        for variant, results in self.results[dimension].items():
            if dataset in results:
                row = {
                    'dataset': dataset,
                    'dimension': dimension,
                    'variant': variant,
                    'description': self.ABLATION_DIMENSIONS[dimension]['variants'][variant]['description'],
                }
                row.update(results[dataset])
                rows.append(row)
        
        if rows:
            df = pd.DataFrame(rows)
            if os.path.exists(csv_path):
                df_existing = pd.read_csv(csv_path)
                df = pd.concat([df_existing, df], ignore_index=True)
                # 去重：同样的dataset和variant只保留最后一次
                df = df.drop_duplicates(subset=['dataset', 'variant'], keep='last')
            df.to_csv(csv_path, index=False)
            print(f"[ablation] Results saved: {csv_path}")
    
    def run_dimension(self, dimension: str):
        """运行单个维度的消融实验"""
        print(f"\n{'='*80}")
        print(f"Ablation Dimension: {self.ABLATION_DIMENSIONS[dimension]['name']}")
        print(f"{'='*80}\n")
        
        variants = self.ABLATION_DIMENSIONS[dimension]['variants']
        
        for dataset in self.datasets:
            print(f"\n[Dataset: {dataset}]")
            
            for variant_name in variants.keys():
                # 训练
                train_info = self._train_model(dimension, variant_name, dataset)
                
                # 初始化结果存储
                if variant_name not in self.results[dimension]:
                    self.results[dimension][variant_name] = {}
                
                self.results[dimension][variant_name][dataset] = train_info.copy()
                
                # 评估
                if train_info['status'] in ['completed', 'skipped']:
                    eval_info = self._evaluate_model(dimension, variant_name, dataset)
                    self.results[dimension][variant_name][dataset].update(eval_info)
            
            # 保存该数据集的结果
            self._save_dimension_results(dimension, dataset)
    
    def run_all(self):
        """运行所有消融实验"""
        print(f"\n{'='*80}")
        print("Comprehensive Ablation Study")
        print(f"{'='*80}")
        print(f"\nConfiguration:")
        print(f"  Datasets: {self.datasets}")
        print(f"  Dimensions: {self.ablation_dimensions}")
        print(f"  Total experiments: {self.stats['total_experiments']}")
        print(f"\nBaseline configuration: {self.baseline_config}\n")
        
        for dimension in self.ablation_dimensions:
            self.run_dimension(dimension)
        
        self._generate_summary_report()
        
        print(f"\n{'='*80}")
        print("Comprehensive Ablation Study Completed")
        print(f"{'='*80}")
        print(f"\nStatistics:")
        print(f"  Total experiments: {self.stats['total_experiments']}")
        print(f"  Completed: {self.stats['completed_experiments']}")
        print(f"  Failed: {self.stats['failed_experiments']}")
        print(f"\nResults saved to: {self.base_dir}/")
    
    def _generate_summary_report(self):
        """生成综合分析报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.base_dir, f"summary_report_{timestamp}.txt")
        
        report = []
        report.append("=" * 80)
        report.append("Comprehensive Ablation Study - Summary Report")
        report.append("=" * 80)
        report.append("")
        
        for dimension in self.ablation_dimensions:
            report.append(f"\n{'='*80}")
            report.append(f"Dimension: {self.ABLATION_DIMENSIONS[dimension]['name']}")
            report.append(f"{'='*80}\n")
            
            for dataset in self.datasets:
                report.append(f"\nDataset: {dataset}\n")
                
                # 收集该维度的所有变体结果
                variant_results = []
                for variant_name, results in self.results[dimension].items():
                    if dataset in results:
                        auc = results[dataset].get('auc', np.nan)
                        f1 = results[dataset].get('f1', np.nan)
                        variant_results.append((
                            variant_name,
                            self.ABLATION_DIMENSIONS[dimension]['variants'][variant_name]['description'],
                            auc,
                            f1
                        ))
                
                # 按AUC排序
                variant_results.sort(key=lambda x: x[2] if not np.isnan(x[2]) else -1, reverse=True)
                
                # 输出排名
                report.append("Performance Ranking (by AUC):")
                for i, (variant_name, description, auc, f1) in enumerate(variant_results, 1):
                    report.append(f"  {i}. {description} ({variant_name})")
                    report.append(f"     AUC: {auc:.6f}, F1: {f1:.6f}")
                
                # 计算最佳与最差的差距
                if len(variant_results) >= 2:
                    best_auc = variant_results[0][2]
                    worst_auc = variant_results[-1][2]
                    if not np.isnan(best_auc) and not np.isnan(worst_auc) and worst_auc > 0:
                        improvement = ((best_auc - worst_auc) / worst_auc * 100)
                        report.append(f"\n  Best vs Worst improvement: {improvement:+.2f}%")
                
                report.append("")
        
        report_text = "\n".join(report)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n[ablation] Summary report saved: {report_path}")
        print(report_text)


if __name__ == "__main__":
    # 示例：运行所有消融实验
    study = ComprehensiveAblationStudy(
        datasets=['trace'],
        ablation_dimensions=['aggregator', 'layers', 'edge_recon', 'representation']
    )
    study.run_all()
