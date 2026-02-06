import os
import torch
import warnings
from typing import Optional, Dict, Any, List
import numpy as np
from sklearn.metrics import confusion_matrix

from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
try:
    # 优先使用消融模型（支持更多参数）
    from model.autoencoder_graphsage_denosing_ablation import build_model
except ImportError:
    # 回退到常规模型
    from model.autoencoder_graphsage_denosing import build_model
from utils.poolers import Pooling
from utils.utils import set_random_seed
from model.eval import batch_level_evaluation, evaluate_entity_level_using_knn
from utils.config import build_args

warnings.filterwarnings('ignore')


def _find_checkpoint(dataset_name: str, method_name: Optional[str] = None) -> Optional[str]:
    """
    查找检查点文件的路径（支持 ablation_study、final_test 与默认 checkpoints）
    
    搜索优先级（从高到低）：
    1) ablation_study/<method>/checkpoints/ablation_<method>_<dataset>.pt
    2) ablation_study/<method>/checkpoints/*<dataset>*.pt（目录内模糊匹配，取首个）
    3) final_test/<method>/checkpoints/<method>_checkpoint_<dataset>.pt
    4) ./checkpoints/<method>_checkpoint_<dataset>.pt
    5) ./checkpoints/checkpoint-<dataset>.pt（回退）
    
    Args:
        dataset_name: 数据集名称
        method_name: 方法名称（可选）。在消融实验中一般为 'full'/'no_denoising'/'no_graphsage'/'baseline'
        
    Returns:
        检查点文件路径，如果未找到则返回None
    """
    # 候选路径列表
    candidates = []
    
    # 1) ablation_study 优先（针对消融实验）
    if method_name:
        abl_dir = os.path.join('.', 'ablation_study', method_name, 'checkpoints')
        # 1.1 精确命名
        candidates.append(os.path.join(abl_dir, f"ablation_{method_name}_{dataset_name}.pt"))
        # 1.2 另一种常见命名
        candidates.append(os.path.join(abl_dir, f"{method_name}_checkpoint_{dataset_name}.pt"))
        # 1.3 目录模糊匹配
        if os.path.isdir(abl_dir):
            try:
                for fname in os.listdir(abl_dir):
                    if fname.endswith('.pt') and dataset_name in fname:
                        candidates.append(os.path.join(abl_dir, fname))
                        break  # 取第一个匹配
            except Exception:
                pass

        # 2) final_test 兼容旧流程
        candidates.append(os.path.join('.', 'final_test', method_name, 'checkpoints', f"{method_name}_checkpoint_{dataset_name}.pt"))
        # 3) 方法特定的全局 checkpoints
        candidates.append(os.path.join('.', 'checkpoints', f"{method_name}_checkpoint_{dataset_name}.pt"))
    
    # 4) 默认全局 checkpoints（训练脚本 main 会保存到这里）
    candidates.append(os.path.join('.', 'checkpoints', f"checkpoint-{dataset_name}.pt"))
    
    # 返回第一个存在的路径
    for path in candidates:
        if os.path.exists(path):
            print(f"[diy_eval] 使用检查点: {path}")
            return path
    
    print(f"[diy_eval] 警告: 未在以下位置找到检查点（dataset={dataset_name}, method={method_name}）:\n  " + "\n  ".join(candidates))
    return None


def _sanitize_embeddings(embeddings: np.ndarray, index: int, split: str) -> np.ndarray:
    """
    清理嵌入向量中的NaN和Inf值
    
    Args:
        embeddings: 嵌入向量数组
        index: 当前样本索引
        split: 数据集划分（train/test）
        
    Returns:
        清理后的嵌入向量
    """
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        print(f"警告: 在{split}集嵌入{index}中检测到NaN/Inf值，已替换为0")
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    return embeddings


def _configure_model_params(args, dataset_name: str) -> None:
    """
    根据数据集配置模型参数
    
    Args:
        args: 参数对象
        dataset_name: 数据集名称
    """
    # helper to set default if not present
    def set_default(args, key, value):
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)

    if dataset_name in ['streamspot', 'wget']:
        set_default(args, 'num_hidden', 256)
        set_default(args, 'num_layers', 4)
    elif dataset_name == 'trace':
        set_default(args, 'num_hidden', 64)
        set_default(args, 'num_layers', 3)
    else:
        set_default(args, 'num_hidden', 64)
        set_default(args, 'num_layers', 3)


def _load_model_checkpoint(model, checkpoint_path: Optional[str], device, dataset_name: str, method_name: Optional[str], *compat_args, **compat_kwargs) -> None:
    """
    加载模型检查点，尽量兼容不同变体：
    - 首次严格加载（strict=True），失败则尝试 strict=False（会跳过不匹配的key）。
    - 对于 no_graphsage/baseline 若误选到 GraphSAGE 权重，或反之，将降级为 strict=False 并继续评估。
    """
    if checkpoint_path is None:
        print(f"[diy_eval] 警告: 未找到数据集={dataset_name}, 方法={method_name}的检查点。使用随机初始化的模型。")
        return
    try:
        state = torch.load(checkpoint_path, map_location=device)
        # 先尝试严格加载
        model.load_state_dict(state, strict=True)
    except Exception as e:
        # 检测权重类型与当前模型是否不匹配
        keys = list(state.keys()) if isinstance(state, dict) else []
        has_graphsage_keys = any(k.startswith('encoder.layers.0.fc_self') for k in keys)
        has_simplegcn_keys = any(k.startswith('encoder.fc_in') for k in keys)
        print(f"[diy_eval] 严格加载失败，降级为兼容加载(strict=False)。原因: {e}")
        if has_graphsage_keys and (method_name in ['no_graphsage', 'baseline']):
            print("[diy_eval] 检测到检查点为GraphSAGE结构，而当前模型为SimpleGCN，将仅加载兼容参数，其余随机初始化。")
        if has_simplegcn_keys and (method_name in ['full', 'no_denoising']):
            print("[diy_eval] 检测到检查点为SimpleGCN结构，而当前模型为GraphSAGE，将仅加载兼容参数，其余随机初始化。")
        try:
            model.load_state_dict(state, strict=False)
        except Exception as e2:
            print(f"[diy_eval] 兼容加载仍失败，使用随机初始化模型。原因: {e2}")
            return


def _create_result_dict(eval_ret) -> Dict[str, float]:
    """
    从评估结果创建结果字典
    
    Args:
        eval_ret: 评估返回值（元组或列表）
        
    Returns:
        包含评估指标的字典
    """
    if eval_ret is None:
        return {
            'auc': float('nan'),
            'std': float('nan'),
            'tp': float('nan'),
            'fp': float('nan'),
            'tn': float('nan'),
            'fn': float('nan')
        }
    
    if not isinstance(eval_ret, (list, tuple)):
        return {'auc': float('nan'), 'std': float('nan')}
    
    result = {
        'auc': float(eval_ret[0]) if len(eval_ret) >= 1 else float('nan'),
        'std': float(eval_ret[1]) if len(eval_ret) >= 2 else float('nan'),
        'tp': float(eval_ret[2]) if len(eval_ret) >= 3 else float('nan'),
        'fp': float(eval_ret[3]) if len(eval_ret) >= 4 else float('nan'),
        'tn': float(eval_ret[4]) if len(eval_ret) >= 5 else float('nan'),
        'fn': float(eval_ret[5]) if len(eval_ret) >= 6 else float('nan')
    }
    return result


def _evaluate_batch_level(args, dataset_name: str, device, checkpoint_path: Optional[str], method_name: Optional[str], eval_method: str) -> Dict[str, float]:
    """
    批量级别评估（用于streamspot和wget数据集）
    
    Args:
        args: 参数对象
        dataset_name: 数据集名称
        device: 计算设备
        checkpoint_path: 检查点路径
        method_name: 方法名称
        
    Returns:
        评估结果字典
    """
    dataset = load_batch_level_dataset(dataset_name)
    args.n_dim = dataset['n_feat']
    args.e_dim = dataset['e_feat']
    
    model = build_model(args)
    _load_model_checkpoint(model, checkpoint_path, device, dataset_name, method_name)
    model = model.to(device)
    
    pooler = Pooling(args.pooling)
    eval_ret = batch_level_evaluation(
        model, pooler, device, eval_method, 
        dataset_name, args.n_dim, args.e_dim
    )
    
    return _create_result_dict(eval_ret)


def _extract_embeddings(model, dataset_name: str, split: str, n_samples: int, device) -> List[np.ndarray]:
    """
    提取嵌入向量
    
    Args:
        model: 模型对象
        dataset_name: 数据集名称
        split: 数据集划分（train/test）
        n_samples: 样本数量
        device: 计算设备
        
    Returns:
        嵌入向量列表
    """
    embeddings = []
    for i in range(n_samples):
        g = load_entity_level_dataset(dataset_name, split, i).to(device)
        emb = model.embed(g).cpu().numpy()
        emb = _sanitize_embeddings(emb, i, split)
        embeddings.append(emb)
        del g
    return embeddings


def _evaluate_entity_level(args, dataset_name: str, device, checkpoint_path: Optional[str], method_name: Optional[str]) -> Dict[str, float]:
    """
    实体级别评估（用于trace等数据集）
    
    Args:
        args: 参数对象
        dataset_name: 数据集名称
        device: 计算设备
        checkpoint_path: 检查点路径
        method_name: 方法名称
        
    Returns:
        评估结果字典
    """
    metadata = load_metadata(dataset_name)
    args.n_dim = metadata['node_feature_dim']
    args.e_dim = metadata['edge_feature_dim']
    
    model = build_model(args)
    _load_model_checkpoint(model, checkpoint_path, device, dataset_name, method_name)
    model = model.to(device)
    model.eval()
    
    malicious, _ = metadata['malicious']
    n_train = metadata['n_train']
    n_test = metadata['n_test']
    
    with torch.no_grad():
        # 提取训练集嵌入
        x_train = _extract_embeddings(model, dataset_name, 'train', n_train, device)
        x_train = np.concatenate(x_train, axis=0)
        x_train = _sanitize_embeddings(x_train, -1, 'train_final')
        
        # 提取测试集嵌入并计算skip_benign
        skip_benign = 0
        x_test_list = []
        for i in range(n_test):
            g = load_entity_level_dataset(dataset_name, 'test', i).to(device)
            if i != n_test - 1:
                skip_benign += g.number_of_nodes()
            emb = model.embed(g).cpu().numpy()
            emb = _sanitize_embeddings(emb, i, 'test')
            x_test_list.append(emb)
            del g
        
        x_test = np.concatenate(x_test_list, axis=0)
        x_test = _sanitize_embeddings(x_test, -1, 'test_final')
        
        # 构建测试标签
        n = x_test.shape[0]
        y_test = np.zeros(n)
        y_test[malicious] = 1.0
        
        # 构建测试索引（排除训练样本）
        test_idx = [i for i in range(n) if i >= skip_benign or y_test[i] == 1.0]
        result_x_test = x_test[test_idx]
        result_y_test = y_test[test_idx]
        
        # 为不同变体避免共享缓存造成的“指标完全相同”问题
        # 该评估函数会使用 ./eval_result/distance_save_{dataset}.pkl 作为缓存
        # 这里在每个变体评估前先删除缓存文件，确保用各自的嵌入重新计算
        try:
            if method_name:
                cache_path = f'./eval_result/distance_save_{dataset_name}.pkl'
                if os.path.exists(cache_path):
                    os.unlink(cache_path)
        except Exception:
            pass

        # 执行评估
        eval_ret = evaluate_entity_level_using_knn(
            dataset_name, x_train, result_x_test, result_y_test
        )
        
        return _create_result_dict(eval_ret)


def _apply_ablation_variant_flags(args, method_name: Optional[str]) -> None:
    """根据方法名设置消融变体开关。不识别的方法名将保持默认。"""
    if not method_name:
        return
    mapping = {
        'full': (True, True),
        'no_denoising': (True, False),
        'no_graphsage': (False, True),
        'baseline': (False, False),
    }
    if method_name in mapping:
        args.use_graphsage, args.use_denoising = mapping[method_name]
        # 为旧检查点兼容：GraphSAGE 使用所有层拼接表示
        args.graphsage_rep_mode = 'concat'
        print(f"[diy_eval] 使用消融变体: {method_name} (GraphSAGE={args.use_graphsage}, Denoising={args.use_denoising}, rep_mode={getattr(args, 'graphsage_rep_mode', None)})")


def main(main_args, method_name: Optional[str] = None, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """
    主评估函数
    
    Args:
        main_args: 从utils.config.build_args()获取的参数对象
        method_name: 可选的方法名称，用于选择加载哪个方法的检查点
        checkpoint_path: 可选的显式检查点路径
        
    Returns:
        包含评估指标的字典，键包括: 'auc', 'std', 'tp', 'fp', 'tn', 'fn'
    """
    # 设置设备
    device = torch.device(main_args.device if main_args.device >= 0 else "cpu")
    dataset_name = main_args.dataset

    # 配置模型参数与消融标志
    _configure_model_params(main_args, dataset_name)
    _apply_ablation_variant_flags(main_args, method_name)
    set_random_seed(0)

    # 查找检查点（优先使用传入的路径，否则搜索）
    if checkpoint_path is None:
        ckpt_path = _find_checkpoint(dataset_name, method_name)
    else:
        ckpt_path = checkpoint_path
        if not os.path.exists(ckpt_path):
             print(f"[diy_eval] 警告: 指定的检查点路径不存在: {ckpt_path}")
             # Fallback to search if specific path fails? Or just let it fail/proceed empty?
             # Let's fallback to search to be safe, or just let _load_model_checkpoint handle missing (it prints warning)
             if not os.path.exists(ckpt_path):
                 print(f"[diy_eval] 尝试自动查找...")
                 ckpt_path = _find_checkpoint(dataset_name, method_name)

    # 批量级别评估（streamspot, wget数据集）
    if dataset_name in ['streamspot', 'wget']:
        return _evaluate_batch_level(main_args, dataset_name, device, ckpt_path, method_name, main_args.eval_method)
    # 实体级别评估（其他数据集）
    return _evaluate_entity_level(main_args, dataset_name, device, ckpt_path, method_name)


if __name__ == '__main__':
    args = build_args()
    args.dataset = 'trace'
    
    # 使用默认检查点位置进行评估
    result = main(args)
    
    # 打印结果
    print(f"#Test_AUC: {result.get('auc', float('nan')):.4f}±{result.get('std', float('nan')):.4f}")
    
    # 如果需要测试特定方法的检查点，可以这样调用:
    # result_with_method = main(args, method_name='baseline')
    # print(result_with_method)