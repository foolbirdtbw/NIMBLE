import os
import torch
import warnings
from typing import Optional, Tuple, Dict, Any
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from model.autoencoder import build_model
from utils.poolers import Pooling
from utils.utils import set_random_seed
import numpy as np
from model.eval import batch_level_evaluation, evaluate_entity_level_using_knn
from utils.config import build_args
from sklearn.metrics import confusion_matrix
warnings.filterwarnings('ignore')


def _find_checkpoint(dataset_name: str, method_name: Optional[str]) -> Optional[str]:
    # 1) final_test method-specific directory (used by comprehensive_test)
    if method_name:
        p1 = os.path.join('.', 'final_test', method_name, 'checkpoints', f"{method_name}_checkpoint_{dataset_name}.pt")
        if os.path.exists(p1):
            return p1
        p2 = os.path.join('.', 'checkpoints', f"{method_name}_checkpoint_{dataset_name}.pt")
        if os.path.exists(p2):
            return p2
    # 2) original global checkpoint
    p3 = os.path.join('.', 'checkpoints', f"checkpoint-{dataset_name}.pt")
    if os.path.exists(p3):
        return p3
    return None


def _compute_confusion_from_preds(y_true, y_pred) -> Tuple[float, float, float, float]:
    # expects binary labels 0/1
    try:
        cm = confusion_matrix(y_true, y_pred).ravel()
        if cm.size == 4:
            tn, fp, fn, tp = cm
            return float(tp), float(fp), float(tn), float(fn)
    except Exception:
        pass
    return float('nan'), float('nan'), float('nan'), float('nan')


def main(main_args, method_name: Optional[str] = None) -> Dict[str, Any]:
    """
    main_args: args object from utils.config.build_args()
    method_name: optional string to choose which method's checkpoint to load
    Returns dict with keys: 'auc', 'std', optionally 'tp','fp','tn','fn'
    """
    device = main_args.device if main_args.device >= 0 else "cpu"
    device = torch.device(device)
    dataset_name = main_args.dataset

    # adjust architecture params similarly to original eval.py
    if dataset_name in ['streamspot', 'wget']:
        main_args.num_hidden = 256
        main_args.num_layers = 4
    else:
        main_args.num_hidden = 64
        main_args.num_layers = 3

    set_random_seed(0)

    # Resolve checkpoint
    ckpt_path = _find_checkpoint(dataset_name, method_name)

    if dataset_name in ['streamspot', 'wget']:
        dataset = load_batch_level_dataset(dataset_name)
        n_node_feat = dataset['n_feat']
        n_edge_feat = dataset['e_feat']
        main_args.n_dim = n_node_feat
        main_args.e_dim = n_edge_feat
        model = build_model(main_args)
        if ckpt_path is None:
            print(f"[diy_eval] Warning: no checkpoint found for dataset={dataset_name}, method={method_name}. Continuing with randomly initialized model.")
        else:
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            except Exception as e:
                print(f"[diy_eval] Could not load checkpoint {ckpt_path}: {e}")
        model = model.to(device)
        pooler = Pooling(main_args.pooling)
        eval_ret = batch_level_evaluation(model, pooler, device, ['knn'], dataset_name, main_args.n_dim, main_args.e_dim)
        # batch_level_evaluation commonly returns (test_auc, test_std)
        test_auc = eval_ret[0] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 1 else float('nan')
        test_std = eval_ret[1] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 2 else float('nan')
        tp = eval_ret[2] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 3 else float('nan')
        fp = eval_ret[3] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 4 else float('nan')
        tn = eval_ret[4] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 5 else float('nan')
        fn = eval_ret[5] if isinstance(eval_ret, (list, tuple)) and len(eval_ret) >= 6 else float('nan')
        # no preds available here in original API, return basic dict
        return {'auc': float(test_auc), 'std': float(test_std), 'tp': float(tp), 'fp': float(fp), 'tn': float(tn), 'fn': float(fn)}
    else:
        metadata = load_metadata(dataset_name)
        main_args.n_dim = metadata['node_feature_dim']
        main_args.e_dim = metadata['edge_feature_dim']
        model = build_model(main_args)
        if ckpt_path is None:
            print(f"[diy_eval] Warning: no checkpoint found for dataset={dataset_name}, method={method_name}. Continuing with randomly initialized model.")
        else:
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            except Exception as e:
                print(f"[diy_eval] Could not load checkpoint {ckpt_path}: {e}")
        model = model.to(device)
        model.eval()
        malicious, _ = metadata['malicious']
        n_train = metadata['n_train']
        n_test = metadata['n_test']

        with torch.no_grad():
            x_train = []
            for i in range(n_train):
                g = load_entity_level_dataset(dataset_name, 'train', i).to(device)
                emb = model.embed(g).cpu().numpy()
                # 检测并处理NaN值
                if np.isnan(emb).any() or np.isinf(emb).any():
                    print(f"Warning: NaN/Inf detected in train embedding {i}, replacing with zeros")
                    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
                x_train.append(emb)
                del g
            x_train = np.concatenate(x_train, axis=0)
            # 最终检查
            if np.isnan(x_train).any() or np.isinf(x_train).any():
                print(f"Warning: NaN/Inf detected in x_train, replacing with zeros")
                x_train = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)

            skip_benign = 0
            x_test = []
            for i in range(n_test):
                g = load_entity_level_dataset(dataset_name, 'test', i).to(device)
                # Exclude training samples from the test set (preserve original logic)
                if i != n_test - 1:
                    skip_benign += g.number_of_nodes()
                emb = model.embed(g).cpu().numpy()
                # 检测并处理NaN值
                if np.isnan(emb).any() or np.isinf(emb).any():
                    print(f"Warning: NaN/Inf detected in test embedding {i}, replacing with zeros")
                    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
                x_test.append(emb)
                del g
            x_test = np.concatenate(x_test, axis=0)
            # 最终检查
            if np.isnan(x_test).any() or np.isinf(x_test).any():
                print(f"Warning: NaN/Inf detected in x_test, replacing with zeros")
                x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)

            n = x_test.shape[0]
            y_test = np.zeros(n)
            y_test[malicious] = 1.0

            # build test index following original logic
            test_idx = []
            for i in range(x_test.shape[0]):
                if i >= skip_benign or y_test[i] == 1.0:
                    test_idx.append(i)
            result_x_test = x_test[test_idx]
            result_y_test = y_test[test_idx]

            eval_ret = evaluate_entity_level_using_knn(dataset_name, x_train, result_x_test, result_y_test)
            # original returns (test_auc, test_std, ..., ...)
            if eval_ret is not None:
                return {'auc': float(eval_ret[0]), 'std': float(eval_ret[1]), 'tp': float(eval_ret[2]), 'fp': float(eval_ret[3]), 'tn': float(eval_ret[4]), 'fn': float(eval_ret[5])}
            else:
                return {'auc': float('nan'), 'std': float('nan'), 'tp': float('nan'), 'fp': float('nan'), 'tn': float('nan'), 'fn': float('nan')}


if __name__ == '__main__':
    args = build_args()
    args.dataset = 'trace'
    # call without method_name (loads default checkpoint locations)
    res = main(args)
    print(f"#Test_AUC: {res.get('auc', float('nan')):.4f}±{res.get('std', float('nan')):.4f}")
    # if you want to test with a method name:
    # res2 = main(args, method_name='baseline')
    # print(res2)