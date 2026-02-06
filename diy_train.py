import os
import random
import torch
import warnings
from tqdm import tqdm
from utils.loaddata import load_batch_level_dataset, load_entity_level_dataset, load_metadata
from model.autoencoder_graphsage_denosing_ablation import build_model
from torch.utils.data.sampler import SubsetRandomSampler
from dgl.dataloading import GraphDataLoader
from model.train import batch_level_train
from utils.utils import set_random_seed, create_optimizer
from utils.config import build_args
warnings.filterwarnings('ignore')


def extract_dataloaders(entries, batch_size):
    random.shuffle(entries)
    train_idx = torch.arange(len(entries))
    train_sampler = SubsetRandomSampler(train_idx)
    train_loader = GraphDataLoader(entries, batch_size=batch_size, sampler=train_sampler)
    return train_loader


def main(main_args):
    device = main_args.device if main_args.device >= 0 else "cpu"
    dataset_name = main_args.dataset
    
    # 只在未设置时才使用数据集默认配置
    # 这样消融实验可以自定义参数
    if dataset_name == 'streamspot':
        if not hasattr(main_args, 'num_hidden') or main_args.num_hidden is None:
            main_args.num_hidden = 256
        if not hasattr(main_args, 'max_epoch') or main_args.max_epoch is None:
            main_args.max_epoch = 5
        if not hasattr(main_args, 'num_layers') or main_args.num_layers is None:
            main_args.num_layers = 4
        if not hasattr(main_args, 'graphsage_rep_mode') or main_args.graphsage_rep_mode is None:
            main_args.graphsage_rep_mode = 'concat'
    elif dataset_name == 'wget':
        if not hasattr(main_args, 'num_hidden') or main_args.num_hidden is None:
            main_args.num_hidden = 256
        if not hasattr(main_args, 'max_epoch') or main_args.max_epoch is None:
            main_args.max_epoch = 2
        if not hasattr(main_args, 'num_layers') or main_args.num_layers is None:
            main_args.num_layers = 4
        if not hasattr(main_args, 'graphsage_rep_mode') or main_args.graphsage_rep_mode is None:
            main_args.graphsage_rep_mode = 'concat'
    else:  # trace 等其他数据集
        if not hasattr(main_args, 'num_hidden') or main_args.num_hidden is None:
            main_args.num_hidden = 64
        if not hasattr(main_args, 'max_epoch') or main_args.max_epoch is None:
            main_args.max_epoch = 40
        if not hasattr(main_args, 'num_layers') or main_args.num_layers is None:
            main_args.num_layers = 3
    set_random_seed(0)

    if dataset_name == 'streamspot' or dataset_name == 'wget':
        if dataset_name == 'streamspot':
            batch_size = 12
        else:
            batch_size = 1
        dataset = load_batch_level_dataset(dataset_name)
        n_node_feat = dataset['n_feat']
        n_edge_feat = dataset['e_feat']
        graphs = dataset['dataset']
        train_index = dataset['train_index']
        main_args.n_dim = n_node_feat
        main_args.e_dim = n_edge_feat
        model = build_model(main_args)
        model = model.to(device)
        optimizer = create_optimizer(main_args.optimizer, model, main_args.lr, main_args.weight_decay)
        model = batch_level_train(model, graphs, (extract_dataloaders(train_index, batch_size)),
                                  optimizer, main_args.max_epoch, device, main_args.n_dim, main_args.e_dim)
        torch.save(model.state_dict(), "./checkpoints/checkpoint-{}.pt".format(dataset_name))
        return model
    else:
        metadata = load_metadata(dataset_name)
        main_args.n_dim = metadata['node_feature_dim']
        main_args.e_dim = metadata['edge_feature_dim']
        model = build_model(main_args)
        model = model.to(device)
        model.train()
        optimizer = create_optimizer(main_args.optimizer, model, main_args.lr, main_args.weight_decay)
        epoch_iter = tqdm(range(main_args.max_epoch))
        n_train = metadata['n_train']
        for epoch in epoch_iter:
            epoch_loss = 0.0
            for i in range(n_train):
                g = load_entity_level_dataset(dataset_name, 'train', i).to(device)
                model.train()
                loss = model(g)
                loss /= n_train
                optimizer.zero_grad()
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()
                del g
            epoch_iter.set_description(f"Epoch {epoch} | train_loss: {epoch_loss:.4f}")
        torch.save(model.state_dict(), "./checkpoints/checkpoint-{}.pt".format(dataset_name))
        save_dict_path = './eval_result/distance_save_{}.pkl'.format(dataset_name)
        if os.path.exists(save_dict_path):
            os.unlink(save_dict_path)
    return model


if __name__ == '__main__':
    args = build_args()
    args.dataset = 'trace'
    main(args)
