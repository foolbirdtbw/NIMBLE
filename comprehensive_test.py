# ...existing code...
import os
import time
from datetime import datetime
import pickle
from typing import Dict, List, Optional, Any, Tuple, Union

import torch
from torch.cuda import max_memory_allocated
import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import build_args
import train as train_module
import diy_eval as eval_module  # diy_eval.main(args, method_name=None)


class ModelEvaluator:
    """
    简洁实现：训练与评估分开。
    1) train_phase(): 只跑训练，记录 training_time, training_memory_usage, checkpoint_path，保存到内存(results)并写入 method-specific metrics CSV（training 列）。
    2) eval_phase(): 只跑评估，读取 eval 返回的 auc,tp,fp,tn,fn 等并合并到 results，同时更新 metrics CSV（把 eval 列追加到对应 dataset 行）。
    """

    # 常量定义
    DEFAULT_DATASETS = ['streamspot', 'wget', 'trace']
    DEFAULT_METHODS = ['graphsage_denosing_epochs40_hiddendim_64_numlayers_3']
    BASE_DIR_NAME = 'final_test'
    CHECKPOINTS_DIR_NAME = 'checkpoints'
    EVAL_METRICS_DIR_NAME = 'eval_metrics'
    MEMORY_UNIT_MB = 1024 ** 2

    def __init__(self, datasets: Optional[List[str]] = None, methods: Optional[List[str]] = None, base_dir_name: Optional[str] = None):
        self.datasets = datasets or self.DEFAULT_DATASETS
        self.methods = methods or self.DEFAULT_METHODS
        self.base_dir_name = base_dir_name or self.BASE_DIR_NAME
        self.base_dir = os.path.join('.', self.base_dir_name)
        self.method_dirs = self._initialize_method_directories()
        # in-memory store: results[dataset][method] = dict (initially training info, later merged eval info)
        self.results: Dict[str, Dict[str, Dict[str, Any]]] = {
            d: {m: {} for m in self.methods} for d in self.datasets
        }

    def _initialize_method_directories(self) -> Dict[str, Dict[str, str]]:
        """初始化方法目录结构"""
        method_dirs = {}
        for method in self.methods:
            method_path = os.path.join(self.base_dir, method)
            method_dirs[method] = {
                'checkpoints_dir': os.path.join(method_path, self.CHECKPOINTS_DIR_NAME),
                'eval_metrics_dir': os.path.join(method_path, self.EVAL_METRICS_DIR_NAME)
            }
            for dir_path in method_dirs[method].values():
                os.makedirs(dir_path, exist_ok=True)
        return method_dirs

    def _checkpoint_path(self, dataset: str, method: str) -> str:
        """获取检查点文件路径"""
        return os.path.join(
            self.method_dirs[method]['checkpoints_dir'],
            f"{method}_checkpoint_{dataset}.pt"
        )

    def _get_metrics_csv_path(self, method: str) -> str:
        """获取指标CSV文件路径"""
        return os.path.join(
            self.method_dirs[method]['eval_metrics_dir'],
            f"{method}_metrics.csv"
        )

    def _append_or_write_csv(self, method: str, row: Dict[str, Any]) -> None:
        """追加或更新CSV文件中的指标行"""
        csv_path = self._get_metrics_csv_path(method)
        df_row = pd.DataFrame([row])
        
        if not os.path.exists(csv_path):
            df_row.to_csv(csv_path, index=False)
            return
        
        df = pd.read_csv(csv_path)
        dataset_name = row.get('dataset')
        mask = df['dataset'] == dataset_name
        
        if mask.any():
            # 更新已存在的数据集行
            idx = df.index[mask][0]
            for key, value in row.items():
                df.at[idx, key] = value
            df.to_csv(csv_path, index=False)
        else:
            # 追加新的数据集行
            df_row.to_csv(csv_path, mode='a', header=False, index=False)

    def _setup_training_args(self, dataset: str, method: str) -> Any:
        """设置训练参数"""
        args = build_args()
        args.dataset = dataset
        
        # Parse parameters from method name
        epoch_match = re.search(r'epochs(\d+)', method)
        if epoch_match:
            args.max_epoch = int(epoch_match.group(1))
            
        hidden_match = re.search(r'hiddendim_(\d+)', method)
        if hidden_match:
            args.num_hidden = int(hidden_match.group(1))

        layer_match = re.search(r'numlayers_(\d+)', method)
        if layer_match:
            args.num_layers = int(layer_match.group(1))
            
        # Parse noise_rate (mask_rate)
        noise_match = re.search(r'noiserate_(\d+)', method)
        if noise_match:
            args.mask_rate = float(noise_match.group(1)) / 100.0  # Convert from percentage

        try:
            setattr(train_module, 'args', args)
        except (AttributeError, TypeError) as e:
            print(f'[train] 设置训练模块参数时出错: {e}')
        return args

    def _get_training_memory_usage(self) -> float:
        """获取训练内存使用量（MB）"""
        try:
            return max_memory_allocated() / self.MEMORY_UNIT_MB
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
            print(f"[train] 无法保存检查点: {e}")
            return ''

    def _train_model(self, dataset: str, method: str) -> Dict[str, Any]:
        """训练单个模型并返回训练信息"""
        ckpt_path = self._checkpoint_path(dataset, method)
        
        # 如果检查点已存在，跳过训练
        if os.path.exists(ckpt_path):
            return {
                'training_time': float('nan'),
                'training_memory_usage': float('nan'),
                'checkpoint_path': ckpt_path
            }
        
        # 执行训练
        args = self._setup_training_args(dataset, method)
        
        start_time = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
        except (RuntimeError, AttributeError):
            pass
        
        model = train_module.main(args)
        training_time = time.time() - start_time
        training_memory = self._get_training_memory_usage()
        saved_ckpt = self._save_checkpoint(model, ckpt_path)
        
        return {
            'training_time': float(training_time),
            'training_memory_usage': float(training_memory),
            'checkpoint_path': saved_ckpt
        }

    def train_phase(self) -> None:
        """执行训练阶段"""
        for dataset in self.datasets:
            for method in self.methods:
                print(f"[train] dataset={dataset} method={method}")
                
                train_info = self._train_model(dataset, method)
                
                # 存储到内存并写入CSV
                self.results[dataset][method] = train_info.copy()
                metrics_row = {
                    'dataset': dataset,
                    'training_time': train_info.get('training_time', np.nan),
                    'training_memory_usage': train_info.get('training_memory_usage', np.nan),
                    'checkpoint_path': train_info.get('checkpoint_path', '')
                }
                self._append_or_write_csv(method, metrics_row)

    def _setup_eval_args(self, dataset: str, method: str) -> Any:
        """设置评估参数"""
        args = build_args()
        args.dataset = dataset

        # Parse parameters from method name to ensure model consistent (if needed by eval)
        epoch_match = re.search(r'epochs(\d+)', method)
        if epoch_match: args.max_epoch = int(epoch_match.group(1))
        
        hidden_match = re.search(r'hiddendim_(\d+)', method)
        if hidden_match: args.num_hidden = int(hidden_match.group(1))

        layer_match = re.search(r'numlayers_(\d+)', method)
        if layer_match: args.num_layers = int(layer_match.group(1))
        
        # Parse noise_rate (mask_rate)
        noise_match = re.search(r'noiserate_(\d+)', method)
        if noise_match: args.mask_rate = float(noise_match.group(1)) / 100.0

        try:
            setattr(eval_module, 'args', args)
        except (AttributeError, TypeError):
            pass
        return args

    def _run_evaluation(self, args: Any, method: str) -> Tuple[Optional[Any], float]:
        """运行评估并返回结果和耗时"""
        start_time = time.time()
        
        # Explicitly get the checkpoint path we expect
        # args.dataset should be set in _setup_eval_args
        ckpt_path = self._checkpoint_path(args.dataset, method)
        
        try:
            # 优先使用带method参数和checkpoint_path的调用方式
            # Assuming diy_eval.main was updated to accept checkpoint_path
            try:
                ret = eval_module.main(args, method, checkpoint_path=ckpt_path)
            except TypeError:
                 # Fallback for old signature? But we just updated it. 
                 # Maybe existing attempts without ckpt_path
                 ret = eval_module.main(args, method)
        except Exception as e:
            print(f"[eval] 评估出错: {e}")
            ret = None
        
        eval_time = time.time() - start_time
        return ret, eval_time

    def _normalize_eval_results(self, eval_ret: Any) -> Dict[str, Any]:
        """将评估结果标准化为字典格式"""
        if isinstance(eval_ret, dict):
            eval_info = eval_ret.copy()
            # 计算 precision, recall, f1, accuracy, fpr
            tp = eval_info.get('tp', 0)
            fp = eval_info.get('fp', 0)
            tn = eval_info.get('tn', 0)
            fn = eval_info.get('fn', 0)

            # 计算关键指标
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
        
        # 未知返回类型，存储原始值
        return {'raw_return': eval_ret}

    def _format_metrics_row(self, dataset: str, merged_results: Dict[str, Any]) -> Dict[str, Any]:
        """格式化指标行数据"""
        return {
            'dataset': dataset,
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
            'checkpoint_path': merged_results.get('checkpoint_path', ''),
            'eval_time': f"{merged_results.get('eval_time', np.nan):.4f}"
        }

    def eval_phase(self) -> None:
        """执行评估阶段"""
        for dataset in self.datasets:
            for method in self.methods:
                print(f"[eval] dataset={dataset} method={method}")
                
                args = self._setup_eval_args(dataset, method)
                eval_ret, eval_time = self._run_evaluation(args, method)
                eval_info = self._normalize_eval_results(eval_ret)
                eval_info['eval_time'] = eval_time
                
                # 合并评估结果到内存中的结果
                merged = self.results[dataset][method].copy()
                merged.update(eval_info)
                self.results[dataset][method] = merged
                
                # 格式化并写入CSV
                metrics_row = self._format_metrics_row(dataset, merged)
                self._append_or_write_csv(method, metrics_row)

    def _get_timestamp(self) -> str:
        """获取当前时间戳字符串"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _save_detailed_results(self, timestamp: str) -> None:
        """保存每个方法的详细结果到pickle文件"""
        for method in self.methods:
            detail = {dataset: self.results[dataset].get(method) for dataset in self.datasets}
            pickle_path = os.path.join(
                self.method_dirs[method]['results_dir'],
                f"detailed_{timestamp}.pkl"
            )
            with open(pickle_path, 'wb') as f:
                pickle.dump(detail, f)

    def _create_summary_dataframe(self) -> pd.DataFrame:
        """创建汇总数据框"""
        rows = []
        for dataset in self.datasets:
            for method in self.methods:
                entry = self.results[dataset].get(method, {})
                rows.append({
                    'Dataset': dataset,
                    'Method': method,
                    'AUC': entry.get('auc', np.nan),
                    'STD': entry.get('std', np.nan),
                    'Precision': entry.get('precision', np.nan),
                    'Recall': entry.get('recall', np.nan),
                    'F1': entry.get('f1', np.nan),
                    'Accuracy': entry.get('accuracy', np.nan),
                    'FPR': entry.get('fpr', np.nan),
                    'TP': entry.get('tp', np.nan),
                    'FP': entry.get('fp', np.nan),
                    'TN': entry.get('tn', np.nan),
                    'FN': entry.get('fn', np.nan),
                    'Training Time (s)': entry.get('training_time', np.nan),
                    'Evaluation Time (s)': entry.get('eval_time', np.nan),
                    'Training Memory (MB)': entry.get('training_memory_usage', np.nan),
                    'Checkpoint': entry.get('checkpoint_path', '')
                })
        return pd.DataFrame(rows)

    def save_results(self) -> pd.DataFrame:
        """保存所有结果并返回汇总数据框"""
        timestamp = self._get_timestamp()
        
        # 保存详细结果（如果results_dir存在）
        for method in self.methods:
            if 'results_dir' in self.method_dirs[method]:
                self._save_detailed_results(timestamp)
                break
        
        # 创建并保存汇总CSV
        summary_df = self._create_summary_dataframe()
        summary_path = os.path.join(self.base_dir, f"summary_{timestamp}.csv")
        summary_df.to_csv(summary_path, index=False)
        
        return summary_df

    def run(self) -> None:
        """运行完整的训练和评估流程"""
        self.train_phase()
        self.eval_phase()


def run_sensitivity_study():
    """运行参数敏感性分析 - Dataset Specific"""
    
    # Baselines
    # Streamspot: hidden=256, layers=4, epoch=5
    # Wget: hidden=256, layers=4, epoch=2
    # Trace: hidden=64, layers=3, epoch=50
    
    configs = [
        {
            'dataset': 'streamspot',
            'base': {'h': 256, 'l': 4, 'e': 5, 'k': 50},  # noise_rate baseline 50%
            'ranges': {
                'h': [128, 256, 384],
                'l': [3, 4, 5],
                'e': [2, 5, 8],
                'k': [30, 40, 50, 60, 70]  # noise_rate percentages
            }
        },
        {
            'dataset': 'wget',
            'base': {'h': 256, 'l': 4,  'e': 2, 'k': 50},
            'ranges': {
                'h': [128, 256, 384],
                'l': [3, 4, 5],
                'e': [2, 3, 4],
                'k': [30, 40, 50, 60, 70]
            }
        },
        {
            'dataset': 'trace',
            'base': {'h': 64, 'l': 3, 'e': 50, 'k': 50},
            'ranges': {
                'h': [32, 64, 96],
                'l': [2, 3, 4],
                'e': [25, 50, 75],
                'k': [30, 40, 50, 60, 70]
            }
        }
    ]

    all_results = []

    print(f"Starting Dataset-Specific Sensitivity Study...")
    
    
    for config in configs:
        dataset = config['dataset']
        base = config['base']
        ranges = config['ranges']
        
        methods = []
        
        # 1. Vary Hidden (fix others to base)
        for h in ranges['h']:
            m = f"graphsage_denosing_epochs{base['e']}_hiddendim_{h}_numlayers_{base['l']}_noiserate_{base['k']}"
            if m not in methods: methods.append(m)
            
        # 2. Vary Layers (fix others to base)
        for l in ranges['l']:
            m = f"graphsage_denosing_epochs{base['e']}_hiddendim_{base['h']}_numlayers_{l}_noiserate_{base['k']}"
            if m not in methods: methods.append(m)
            
        # 3. Vary Epochs (fix others to base)
        for e in ranges['e']:
            m = f"graphsage_denosing_epochs{e}_hiddendim_{base['h']}_numlayers_{base['l']}_noiserate_{base['k']}"
            if m not in methods: methods.append(m)
            
        # 4. Vary Noise Rate (fix others to base)
        for k in ranges['k']:
            m = f"graphsage_denosing_epochs{base['e']}_hiddendim_{base['h']}_numlayers_{base['l']}_noiserate_{k}"
            if m not in methods: methods.append(m)
            
        print(f"Running for {dataset}: {len(methods)} configurations")
        print(methods)
        
        # Run evaluator for THIS dataset only
        # Note: we use the SAME base_dir_name so all results go effectively to the same place structure-wise,
        # but we handle them per-dataset here.
        evaluator = ModelEvaluator(
            datasets=[dataset], 
            methods=methods, 
            base_dir_name='sensitivity_test'
        )
        evaluator.run()
        df = evaluator.save_results()
        all_results.append(df)

    # Combine all results for reporting
    full_df = pd.concat(all_results, ignore_index=True)
    
    # Save combined summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_summary_path = os.path.join('.', 'sensitivity_test', f"full_summary_{timestamp}.csv")
    full_df.to_csv(full_summary_path, index=False)
    
    # Generate Plots and Tables
    generate_report(full_df)

def generate_report(df: pd.DataFrame):
    """生成图表和LaTeX表格 - Dataset Specific"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = os.path.join('.', 'report')
    os.makedirs(report_dir, exist_ok=True)
    
    # Extract params
    # Note: Regex might fail if format differs, but we generated them so it should be fine.
    df['epochs'] = df['Method'].apply(lambda x: int(re.search(r'epochs(\d+)', x).group(1)) if re.search(r'epochs(\d+)', x) else 0)
    df['hidden'] = df['Method'].apply(lambda x: int(re.search(r'hiddendim_(\d+)', x).group(1)) if re.search(r'hiddendim_(\d+)', x) else 0)
    df['layers'] = df['Method'].apply(lambda x: int(re.search(r'numlayers_(\d+)', x).group(1)) if re.search(r'numlayers_(\d+)', x) else 0)
    df['noiserate'] = df['Method'].apply(lambda x: int(re.search(r'noiserate_(\d+)', x).group(1)) if re.search(r'noiserate_(\d+)', x) else 50)
    
    df = df.dropna(subset=['AUC'])

    datasets = df['Dataset'].unique()
    
    for dataset in datasets:
        sub_df = df[df['Dataset'] == dataset]
        if sub_df.empty: continue
        
        # Determine baselines for this dataset (most frequent values)
        base_h = sub_df['hidden'].mode()[0]
        base_l = sub_df['layers'].mode()[0]
        base_e = sub_df['epochs'].mode()[0]
        base_k = sub_df['noiserate'].mode()[0]
        
        print(f"Generating report for {dataset} (Base: H={base_h}, L={base_l}, E={base_e}, K={base_k})")

        # 1. Hidden Sensitivity (fix L=base_l, E=base_e)
        df_h = sub_df[(sub_df['layers'] == base_l) & (sub_df['epochs'] == base_e)].sort_values('hidden')
        if not df_h.empty:
            plt.figure(figsize=(8, 5))
            sns.lineplot(data=df_h, x='hidden', y='AUC', marker='o')
            plt.title(f'Hidden Dim Sensitivity - {dataset}')
            plt.xlabel('Hidden Dimensions')
            plt.ylabel('AUC')
            plt.savefig(os.path.join(report_dir, f'sens_hidden_{dataset}_{timestamp}.png'))
            plt.close()

        # 2. Layers Sensitivity (fix H=base_h, E=base_e)
        df_l = sub_df[(sub_df['hidden'] == base_h) & (sub_df['epochs'] == base_e)].sort_values('layers')
        if not df_l.empty:
            plt.figure(figsize=(8, 5))
            sns.lineplot(data=df_l, x='layers', y='AUC', marker='o')
            plt.title(f'Layers Sensitivity - {dataset}')
            plt.xlabel('Number of Layers')
            plt.ylabel('AUC')
            plt.savefig(os.path.join(report_dir, f'sens_layers_{dataset}_{timestamp}.png'))
            plt.close()

        # 3. Epochs Sensitivity (fix H=base_h, L=base_l, K=base_k)
        df_e = sub_df[(sub_df['hidden'] == base_h) & (sub_df['layers'] == base_l) & (sub_df['noiserate'] == base_k)].sort_values('epochs')
        if not df_e.empty:
            plt.figure(figsize=(8, 5))
            sns.lineplot(data=df_e, x='epochs', y='AUC', marker='o')
            plt.title(f'Epochs Sensitivity - {dataset}')
            plt.xlabel('Epochs')
            plt.ylabel('AUC')
            plt.savefig(os.path.join(report_dir, f'sens_epochs_{dataset}_{timestamp}.png'))
            plt.close()
            
        # 4. Noise Rate Sensitivity (fix H=base_h, L=base_l, E=base_e)
        df_k = sub_df[(sub_df['hidden'] == base_h) & (sub_df['layers'] == base_l) & (sub_df['epochs'] == base_e)].sort_values('noiserate')
        if not df_k.empty:
            plt.figure(figsize=(8, 5))
            sns.lineplot(data=df_k, x='noiserate', y='AUC', marker='o')
            plt.title(f'Noise Rate Sensitivity - {dataset}')
            plt.xlabel('Noise Rate (%)')
            plt.ylabel('AUC')
            plt.savefig(os.path.join(report_dir, f'sens_noiserate_{dataset}_{timestamp}.png'))
            plt.close()

    # 4. Evaluation Time Table (Full)
    latex_table = df[['Dataset', 'Method', 'AUC', 'Evaluation Time (s)']].to_latex(index=False, float_format="%.4f")
    with open(os.path.join(report_dir, f'table_{timestamp}.tex'), 'w') as f:
        f.write(latex_table)
        
    print(f"Reports generated in {report_dir}")


if __name__ == "__main__":
    # evaluator = ModelEvaluator()
    # evaluator.run()
    
    # Switch to run sensitivity study
    run_sensitivity_study()
# ...existing code...