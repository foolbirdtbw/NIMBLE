# ...existing code...
import os
import time
from datetime import datetime
import pickle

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

    def __init__(self, datasets=None, methods=None):
        self.datasets = datasets or ['trace']
        self.methods = methods or ['baseline']
        self.base_dir = os.path.join('.', 'final_test')
        self.method_dirs = {}
        for m in self.methods:
            method_path = os.path.join(self.base_dir, m)
            self.method_dirs[m] = {
                'checkpoints_dir': os.path.join(method_path, 'checkpoints'),
                'eval_metrics_dir': os.path.join(method_path, 'eval_metrics')
            }
            for p in self.method_dirs[m].values():
                os.makedirs(p, exist_ok=True)

        # in-memory store: results[dataset][method] = dict (initially training info, later merged eval info)
        self.results = {d: {m: {} for m in self.methods} for d in self.datasets}

    def _checkpoint_path(self, dataset, method):
        return os.path.join(self.method_dirs[method]['checkpoints_dir'], f"{method}_checkpoint_{dataset}.pt")

    def _append_or_write_csv(self, method, row):
        csv_path = os.path.join(self.method_dirs[method]['eval_metrics_dir'], f"{method}_metrics.csv")
        df_row = pd.DataFrame([row])
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            # if dataset row exists, update it with new columns (merge)
            mask = df['dataset'] == row.get('dataset')
            if mask.any():
                # update first matching row
                idx = df.index[mask][0]
                for k, v in row.items():
                    df.at[idx, k] = v
                df.to_csv(csv_path, index=False)
                return
            else:
                # append
                df_row.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df_row.to_csv(csv_path, index=False)

    def train_phase(self):
        for dataset in self.datasets:
            for method in self.methods:
                print(f"[train] dataset={dataset} method={method}")
                args = build_args()
                args.dataset = dataset
                # allow train module to access args if needed
                try:
                    setattr(train_module, 'args', args)
                except Exception:
                    pass

                ckpt_path = self._checkpoint_path(dataset, method)
                # if checkpoint exists, skip actual training but store minimal info
                if os.path.exists(ckpt_path):
                    train_info = {
                        'training_time': float('nan'),
                        'training_memory_usage': float('nan'),
                        'checkpoint_path': ckpt_path
                    }
                else:
                    start = time.time()
                    try:
                        torch.cuda.reset_peak_memory_stats()
                    except Exception:
                        pass
                    model = None
                    try:
                        model = train_module.main(args)
                    except Exception as e:
                        print(f"[train] error for {dataset} {method}: {e}")
                    training_time = time.time() - start
                    try:
                        training_memory = max_memory_allocated() / 1024**2
                    except Exception:
                        training_memory = float('nan')

                    # attempt to save checkpoint to method-specific path if model/state_dict available
                    saved_ckpt = ''
                    try:
                        if model is not None:
                            torch.save(model.state_dict(), ckpt_path)
                            saved_ckpt = ckpt_path
                    except Exception as e:
                        print(f"[train] could not save checkpoint: {e}")
                        saved_ckpt = ''

                    train_info = {
                        'training_time': float(training_time),
                        'training_memory_usage': float(training_memory),
                        'checkpoint_path': saved_ckpt
                    }

                # store in-memory and write training-only row to CSV
                self.results[dataset][method] = train_info.copy()
                metrics_row = {
                    'dataset': dataset,
                    'training_time': train_info.get('training_time', np.nan),
                    'training_memory_usage': train_info.get('training_memory_usage', np.nan),
                    'checkpoint_path': train_info.get('checkpoint_path', '')
                }
                self._append_or_write_csv(method, metrics_row)

    def eval_phase(self):
        for dataset in self.datasets:
            for method in self.methods:
                print(f"[eval] dataset={dataset} method={method}")
                args = build_args()
                args.dataset = dataset
                try:
                    setattr(eval_module, 'args', args)
                except Exception:
                    pass

                try:
                    # diy_eval.main(args, method) preferred
                    eval_ret = eval_module.main(args, method)
                except TypeError:
                    eval_ret = eval_module.main(args)
                except Exception as e:
                    print(f"[eval] error for {dataset} {method}: {e}")
                    eval_ret = None

                # normalize eval_ret into dict with keys auc,std,tp,fp,tn,fn
                eval_info = {}
                if isinstance(eval_ret, dict):
                    eval_info = eval_ret.copy()
                elif isinstance(eval_ret, (list, tuple)):
                    if len(eval_ret) >= 1:
                        eval_info['auc'] = eval_ret[0]
                    if len(eval_ret) >= 2:
                        eval_info['std'] = eval_ret[1]
                    if len(eval_ret) >= 3:
                        maybe = eval_ret[2]
                        if isinstance(maybe, (list, tuple)) and len(maybe) == 4:
                            eval_info.update({'tp': maybe[0], 'fp': maybe[1], 'tn': maybe[2], 'fn': maybe[3]})
                else:
                    # unknown return -> store raw
                    eval_info = {'raw_return': eval_ret}

                # merge into in-memory results and update CSV (adds auc,tp,fp,tn,fn)
                merged = self.results[dataset][method].copy()
                merged.update(eval_info)
                self.results[dataset][method] = merged

                metrics_row = {
                    'dataset': dataset,
                    'training_time': merged.get('training_time', np.nan),
                    'training_memory_usage': merged.get('training_memory_usage', np.nan),
                    'auc': f"{merged.get('auc', np.nan):.6f}",
                    'std': f"{merged.get('std', np.nan):.6f}",
                    'tp': f"{merged.get('tp', np.nan):.2f}",
                    'fp': f"{merged.get('fp', np.nan):.2f}",
                    'tn': f"{merged.get('tn', np.nan):.2f}",
                    'fn': f"{merged.get('fn', np.nan):.2f}",
                    'checkpoint_path': merged.get('checkpoint_path', '')
                }
                self._append_or_write_csv(method, metrics_row)

    def save_results(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # per-method detailed pickle
        for m in self.methods:
            detail = {d: self.results[d].get(m) for d in self.datasets}
            p = os.path.join(self.method_dirs[m]['results_dir'], f"detailed_{ts}.pkl")
            with open(p, 'wb') as f:
                pickle.dump(detail, f)
        # summary
        rows = []
        for d in self.datasets:
            for m in self.methods:
                entry = self.results[d].get(m) or {}
                rows.append({
                    'Dataset': d,
                    'Method': m,
                    'AUC': entry.get('auc', np.nan),
                    'STD': entry.get('std', np.nan),
                    'Training Time (s)': entry.get('training_time', np.nan),
                    'Training Memory (MB)': entry.get('training_memory_usage', np.nan),
                    'Checkpoint': entry.get('checkpoint_path', '')
                })
        df = pd.DataFrame(rows)
        full_path = os.path.join(self.base_dir, f"summary_{ts}.csv")
        df.to_csv(full_path, index=False)
        return df

    def run(self):
        # self.train_phase()
        self.eval_phase()


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.run()
# ...existing code...