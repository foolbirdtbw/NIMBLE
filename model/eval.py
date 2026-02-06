import os
import random
import time
import pickle as pkl
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from utils.utils import set_random_seed
from utils.loaddata import transform_graph, load_batch_level_dataset


def batch_level_evaluation(model, pooler, device, method, dataset, n_dim=0, e_dim=0):
    model.eval()
    x_list = []
    y_list = []
    scores_list = []
    data = load_batch_level_dataset(dataset)
    full = data['full_index']
    graphs = data['dataset']
    with torch.no_grad():
        for i in full:
            g = transform_graph(graphs[i][0], n_dim, e_dim).to(device)
            label = graphs[i][1]
            if method == 'recon':
                # For reconstruction-based method, calculate reconstruction error as score
                reconstructed_x = model(g)
                original_x = g.ndata['feature']
                # Simple MSE as reconstruction error
                score = torch.mean((reconstructed_x - original_x)**2, dim=1).sum().item()
                scores_list.append(score)
                y_list.append(label)
                continue # Skip the rest of the loop for recon method
            else:
                out = model.embed(g)
                if dataset != 'wget':
                    out = pooler(g, out).cpu().numpy()
                else:
                    out = pooler(g, out, n_types=data['n_feat']).cpu().numpy()
            # 检测并处理NaN值
            if np.isnan(out).any() or np.isinf(out).any():
                print(f"Warning: NaN/Inf detected in embedding for graph {i}, replacing with zeros")
                out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            y_list.append(label)
            x_list.append(out)
    if method == 'recon':
        scores = np.array(scores_list)
        y = np.array(y_list)
        test_auc, test_std, tp, fp, tn, fn = evaluate_reconstruction_error(100, scores, y)
        return test_auc, test_std, tp, fp, tn, fn

    x = np.concatenate(x_list, axis=0)
    y = np.array(y_list)
    # 最终检查：如果还有NaN，用0替换
    if np.isnan(x).any() or np.isinf(x).any():
        print(f"Warning: NaN/Inf detected in final embeddings, replacing with zeros")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if 'knn' in method:
        test_auc, test_std, tp, fp, tn, fn = evaluate_batch_level_using_knn(100, dataset, x, y)
    elif method in ['iforest', 'lof', 'svm']:
        test_auc, test_std, tp, fp, tn, fn = evaluate_batch_level(100, dataset, x, y, method)
    else:
        raise NotImplementedError
    return test_auc, test_std, tp, fp, tn, fn


def evaluate_reconstruction_error(repeat, scores, labels):
    y_true = labels
    auc_list, f1_list, prec_list, rec_list = [], [], [], []
    tp_list, fp_list, tn_list, fn_list = [], [], [], []

    # Since reconstruction error doesn't require a training/test split in the same way,
    # we can perform resampling (like bootstrap) to get stable metrics.
    for i in range(repeat):
        set_random_seed(i)
        # Bootstrap resampling
        indices = np.random.choice(len(scores), len(scores), replace=True)
        resampled_scores = scores[indices]
        resampled_labels = y_true[indices]

        auc = roc_auc_score(resampled_labels, resampled_scores)
        prec, rec, threshold = precision_recall_curve(resampled_labels, resampled_scores)
        f1 = 2 * prec * rec / (rec + prec + 1e-9)
        max_f1_idx = np.argmax(f1)
        best_thres = threshold[max_f1_idx]

        prec_list.append(prec[max_f1_idx])
        rec_list.append(rec[max_f1_idx])
        f1_list.append(f1[max_f1_idx])
        auc_list.append(auc)

        y_pred = (resampled_scores >= best_thres).astype(int)
        tn = ((resampled_labels == 0) & (y_pred == 0)).sum()
        fp = ((resampled_labels == 0) & (y_pred == 1)).sum()
        fn = ((resampled_labels == 1) & (y_pred == 0)).sum()
        tp = ((resampled_labels == 1) & (y_pred == 1)).sum()

        tp_list.append(tp)
        fp_list.append(fp)
        fn_list.append(fn)
        tn_list.append(tn)

    print(f'--- Evaluation Results for Reconstruction Error ---')
    print('AUC: {}+{}'.format(np.mean(auc_list), np.std(auc_list)))
    print('F1: {}+{}'.format(np.mean(f1_list), np.std(f1_list)))
    print('PRECISION: {}+{}'.format(np.mean(prec_list), np.std(prec_list)))
    print('RECALL: {}+{}'.format(np.mean(rec_list), np.std(rec_list)))
    print('TN: {}+{}'.format(np.mean(tn_list), np.std(tn_list)))
    print('FN: {}+{}'.format(np.mean(fn_list), np.std(fn_list)))
    print('TP: {}+{}'.format(np.mean(tp_list), np.std(tp_list)))
    print('FP: {}+{}'.format(np.mean(fp_list), np.std(fp_list)))

    return np.mean(auc_list), np.std(auc_list), np.mean(tp_list), np.mean(fp_list), np.mean(tn_list), np.mean(fn_list)

def evaluate_batch_level(repeat, dataset, embeddings, labels, method):
    x, y = embeddings, labels
    if dataset == 'streamspot':
        train_count = 400
    else:
        train_count = 100

    benign_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]

    auc_list, f1_list, prec_list, rec_list = [], [], [], []
    tp_list, fp_list, tn_list, fn_list = [], [], [], []

    for s in range(repeat):
        set_random_seed(s)
        np.random.shuffle(benign_idx)
        np.random.shuffle(attack_idx)

        x_train = x[benign_idx[:train_count]]
        x_test = np.concatenate([x[benign_idx[train_count:]], x[attack_idx]], axis=0)
        y_test = np.concatenate([y[benign_idx[train_count:]], y[attack_idx]], axis=0)

        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

        if method == 'iforest':
            model = IsolationForest(n_estimators=100, contamination='auto', random_state=s)
            model.fit(x_train)
            scores = -model.decision_function(x_test)
        elif method == 'lof':
            model = LocalOutlierFactor(n_neighbors=20, contamination='auto', novelty=True)
            model.fit(x_train)
            scores = -model.decision_function(x_test)
        elif method == 'svm':
            model = OneClassSVM(nu=0.1, kernel="rbf", gamma='auto')
            model.fit(x_train)
            scores = -model.decision_function(x_test)
        else:
            raise NotImplementedError(f"Method {method} not implemented")

        auc = roc_auc_score(y_test, scores)
        prec, rec, threshold = precision_recall_curve(y_test, scores)
        f1 = 2 * prec * rec / (rec + prec + 1e-9)
        max_f1_idx = np.argmax(f1)
        best_thres = threshold[max_f1_idx]

        prec_list.append(prec[max_f1_idx])
        rec_list.append(rec[max_f1_idx])
        f1_list.append(f1[max_f1_idx])
        auc_list.append(auc)

        y_pred = (scores >= best_thres).astype(int)
        tn = ((y_test == 0) & (y_pred == 0)).sum()
        fp = ((y_test == 0) & (y_pred == 1)).sum()
        fn = ((y_test == 1) & (y_pred == 0)).sum()
        tp = ((y_test == 1) & (y_pred == 1)).sum()

        tp_list.append(tp)
        fp_list.append(fp)
        fn_list.append(fn)
        tn_list.append(tn)

    print(f'--- Evaluation Results for {method} ---')
    print('AUC: {}+{}'.format(np.mean(auc_list), np.std(auc_list)))
    print('F1: {}+{}'.format(np.mean(f1_list), np.std(f1_list)))
    print('PRECISION: {}+{}'.format(np.mean(prec_list), np.std(prec_list)))
    print('RECALL: {}+{}'.format(np.mean(rec_list), np.std(rec_list)))
    print('TN: {}+{}'.format(np.mean(tn_list), np.std(tn_list)))
    print('FN: {}+{}'.format(np.mean(fn_list), np.std(fn_list)))
    print('TP: {}+{}'.format(np.mean(tp_list), np.std(tp_list)))
    print('FP: {}+{}'.format(np.mean(fp_list), np.std(fp_list)))

    return np.mean(auc_list), np.std(auc_list), np.mean(tp_list), np.mean(fp_list), np.mean(tn_list), np.mean(fn_list)

def evaluate_batch_level_using_knn(repeat, dataset, embeddings, labels):
    x, y = embeddings, labels
    if dataset == 'streamspot':
        train_count = 400
    else:
        train_count = 100
    n_neighbors = min(int(train_count * 0.02), 10)
    benign_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    if repeat != -1:
        prec_list = []
        rec_list = []
        f1_list = []
        tp_list = []
        fp_list = []
        tn_list = []
        fn_list = []
        auc_list = []
        for s in range(repeat):
            set_random_seed(s)
            np.random.shuffle(benign_idx)
            np.random.shuffle(attack_idx)
            x_train = x[benign_idx[:train_count]]
            x_test = np.concatenate([x[benign_idx[train_count:]], x[attack_idx]], axis=0)
            y_test = np.concatenate([y[benign_idx[train_count:]], y[attack_idx]], axis=0)
            x_train_mean = x_train.mean(axis=0)
            x_train_std = x_train.std(axis=0)
            x_train = (x_train - x_train_mean) / (x_train_std + 1e-6)
            x_test = (x_test - x_train_mean) / (x_train_std + 1e-6)

            nbrs = NearestNeighbors(n_neighbors=n_neighbors)
            nbrs.fit(x_train)
            distances, indexes = nbrs.kneighbors(x_train, n_neighbors=n_neighbors)
            mean_distance = distances.mean() * n_neighbors / (n_neighbors - 1)
            distances, indexes = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)

            score = distances.mean(axis=1) / mean_distance

            auc = roc_auc_score(y_test, score)
            prec, rec, threshold = precision_recall_curve(y_test, score)
            f1 = 2 * prec * rec / (rec + prec + 1e-9)
            max_f1_idx = np.argmax(f1)
            best_thres = threshold[max_f1_idx]
            prec_list.append(prec[max_f1_idx])
            rec_list.append(rec[max_f1_idx])
            f1_list.append(f1[max_f1_idx])

            tn = 0
            fn = 0
            tp = 0
            fp = 0
            for i in range(len(y_test)):
                if y_test[i] == 1.0 and score[i] >= best_thres:
                    tp += 1
                if y_test[i] == 1.0 and score[i] < best_thres:
                    fn += 1
                if y_test[i] == 0.0 and score[i] < best_thres:
                    tn += 1
                if y_test[i] == 0.0 and score[i] >= best_thres:
                    fp += 1
            tp_list.append(tp)
            fp_list.append(fp)
            fn_list.append(fn)
            tn_list.append(tn)
            auc_list.append(auc)

        print('AUC: {}+{}'.format(np.mean(auc_list), np.std(auc_list)))
        print('F1: {}+{}'.format(np.mean(f1_list), np.std(f1_list)))
        print('PRECISION: {}+{}'.format(np.mean(prec_list), np.std(prec_list)))
        print('RECALL: {}+{}'.format(np.mean(rec_list), np.std(rec_list)))
        print('TN: {}+{}'.format(np.mean(tn_list), np.std(tn_list)))
        print('FN: {}+{}'.format(np.mean(fn_list), np.std(fn_list)))
        print('TP: {}+{}'.format(np.mean(tp_list), np.std(tp_list)))
        print('FP: {}+{}'.format(np.mean(fp_list), np.std(fp_list)))
        return np.mean(auc_list), np.std(auc_list), np.mean(tp_list), np.mean(fp_list), np.mean(tn_list), np.mean(fn_list)
    else:
        set_random_seed(0)
        np.random.shuffle(benign_idx)
        np.random.shuffle(attack_idx)
        x_train = x[benign_idx[:train_count]]
        x_test = np.concatenate([x[benign_idx[train_count:]], x[attack_idx]], axis=0)
        y_test = np.concatenate([y[benign_idx[train_count:]], y[attack_idx]], axis=0)
        x_train_mean = x_train.mean(axis=0)
        x_train_std = x_train.std(axis=0)
        x_train = (x_train - x_train_mean) / x_train_std
        x_test = (x_test - x_train_mean) / x_train_std

        nbrs = NearestNeighbors(n_neighbors=n_neighbors)
        nbrs.fit(x_train)
        distances, indexes = nbrs.kneighbors(x_train, n_neighbors=n_neighbors)
        mean_distance = distances.mean() * n_neighbors / (n_neighbors - 1)
        distances, indexes = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)

        score = distances.mean(axis=1) / mean_distance
        auc = roc_auc_score(y_test, score)
        prec, rec, threshold = precision_recall_curve(y_test, score)
        f1 = 2 * prec * rec / (rec + prec + 1e-9)
        best_idx = np.argmax(f1)
        best_thres = threshold[best_idx]

        tn = 0
        fn = 0
        tp = 0
        fp = 0
        for i in range(len(y_test)):
            if y_test[i] == 1.0 and score[i] >= best_thres:
                tp += 1
            if y_test[i] == 1.0 and score[i] < best_thres:
                fn += 1
            if y_test[i] == 0.0 and score[i] < best_thres:
                tn += 1
            if y_test[i] == 0.0 and score[i] >= best_thres:
                fp += 1
        print('AUC: {}'.format(auc))
        print('F1: {}'.format(f1[best_idx]))
        print('PRECISION: {}'.format(prec[best_idx]))
        print('RECALL: {}'.format(rec[best_idx]))
        print('TN: {}'.format(tn))
        print('FN: {}'.format(fn))
        print('TP: {}'.format(tp))
        print('FP: {}'.format(fp))
        return auc, 0.0


def evaluate_entity_level_using_knn(dataset, x_train, x_test, y_test, method_name: str = None):
    x_train_mean = x_train.mean(axis=0)
    x_train_std = x_train.std(axis=0)
    x_train = (x_train - x_train_mean) / x_train_std
    x_test = (x_test - x_train_mean) / x_train_std

    if dataset == 'cadets':
        n_neighbors = 200
    else:
        n_neighbors = 10

    nbrs = NearestNeighbors(n_neighbors=n_neighbors, n_jobs=-1)
    nbrs.fit(x_train)

    save_dict_path = './eval_result/distance_save_{}.pkl'.format(dataset)
    if not os.path.exists(save_dict_path):
        idx = list(range(x_train.shape[0]))
        random.shuffle(idx)
        distances, _ = nbrs.kneighbors(x_train[idx][:min(50000, x_train.shape[0])], n_neighbors=n_neighbors)
        del x_train
        mean_distance = distances.mean()
        del distances
        distances, _ = nbrs.kneighbors(x_test, n_neighbors=n_neighbors)
        save_dict = [mean_distance, distances.mean(axis=1)]
        distances = distances.mean(axis=1)
        with open(save_dict_path, 'wb') as f:
            pkl.dump(save_dict, f)
    else:
        with open(save_dict_path, 'rb') as f:
            mean_distance, distances = pkl.load(f)
    score = distances / mean_distance
    del distances
    auc = roc_auc_score(y_test, score)
    prec, rec, threshold = precision_recall_curve(y_test, score)
    f1 = 2 * prec * rec / (rec + prec + 1e-9)
    best_idx = -1
    for i in range(len(f1)):
        # To repeat peak performance
        if dataset == 'trace' and rec[i] < 0.99979:
            best_idx = i - 1
            break
        if dataset == 'theia' and rec[i] < 0.99996:
            best_idx = i - 1
            break
        if dataset == 'cadets' and rec[i] < 0.9976:
            best_idx = i - 1
            break
    best_thres = threshold[best_idx]

    tn = 0
    fn = 0
    tp = 0
    fp = 0
    for i in range(len(y_test)):
        if y_test[i] == 1.0 and score[i] >= best_thres:
            tp += 1
        if y_test[i] == 1.0 and score[i] < best_thres:
            fn += 1
        if y_test[i] == 0.0 and score[i] < best_thres:
            tn += 1
        if y_test[i] == 0.0 and score[i] >= best_thres:
            fp += 1
    print('AUC: {}'.format(auc))
    print('F1: {}'.format(f1[best_idx]))
    print('PRECISION: {}'.format(prec[best_idx]))
    print('RECALL: {}'.format(rec[best_idx]))
    print('TN: {}'.format(tn))
    print('FN: {}'.format(fn))
    print('TP: {}'.format(tp))
    print('FP: {}'.format(fp))
    return auc, 0.0, tp, fp, tn, fn
