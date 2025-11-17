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
    DEFAULT_DATASETS = ['streamspot','wget','trace']
    DEFAULT_METHODS = ['new_baseline']
    BASE_DIR_NAME = 'final_test'
    CHECKPOINTS_DIR_NAME = 'checkpoints'
    EVAL_METRICS_DIR_NAME = 'eval_metrics'
    MEMORY_UNIT_MB = 1024 ** 2

    def __init__(self, datasets: Optional[List[str]] = None, methods: Optional[List[str]] = None):
        self.datasets = datasets or self.DEFAULT_DATASETS
        self.methods = methods or self.DEFAULT_METHODS
        self.base_dir = os.path.join('.', self.BASE_DIR_NAME)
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

    def _setup_training_args(self, dataset: str) -> Any:
        """设置训练参数"""
        args = build_args()
        args.dataset = dataset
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
        args = self._setup_training_args(dataset)
        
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

    def _setup_eval_args(self, dataset: str) -> Any:
        """设置评估参数"""
        args = build_args()
        args.dataset = dataset
        try:
            setattr(eval_module, 'args', args)
        except (AttributeError, TypeError):
            pass
        return args

    def _run_evaluation(self, args: Any, method: str) -> Optional[Any]:
        """运行评估并返回结果"""
        try:
            # 优先使用带method参数的调用方式
            return eval_module.main(args, method)
        except TypeError:
            # 回退到不带method参数的调用方式
            return eval_module.main(args)
        except Exception as e:
            print(f"[eval] 评估出错: {e}")
            return None

    def _normalize_eval_results(self, eval_ret: Any) -> Dict[str, Any]:
        """将评估结果标准化为字典格式"""
        if isinstance(eval_ret, dict):
            return eval_ret.copy()
        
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
            'checkpoint_path': merged_results.get('checkpoint_path', '')
        }

    def eval_phase(self) -> None:
        """执行评估阶段"""
        for dataset in self.datasets:
            for method in self.methods:
                print(f"[eval] dataset={dataset} method={method}")
                
                args = self._setup_eval_args(dataset)
                eval_ret = self._run_evaluation(args, method)
                eval_info = self._normalize_eval_results(eval_ret)
                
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
                    'Training Time (s)': entry.get('training_time', np.nan),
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


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.run()
# ...existing code...