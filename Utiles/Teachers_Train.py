import torch
import os
from Models.Node_Level.BWGNN import BWGNN
from Models.Edge_Level.BWGNN import BWGNN_Edge
from Models.Node_Level.UA2 import UA2
from Models.Edge_Level.UA2 import UA2_Edge
from Utiles.unKnn import preprocess_data, up_data
from copy import deepcopy
from sklearn.metrics import roc_auc_score


def teacher_checkpoint_name(args, iter, task_type, model_name):
    return (
        f'seed{args.seed}_{iter}_{task_type}_{model_name}_lr{args.teacher_lr}_epochs{args.epochs}'
        f'_pat{args.patience}_h{args.hidden_dim}.pt'
    )


def find_teacher_checkpoint(root, args, iter, task_type, model_name):
    save_T = os.path.join(root, teacher_checkpoint_name(args, iter, task_type, model_name))
    if os.path.exists(save_T):
        return save_T
    return None


def get_teachers(args, Dataset, root, iter, verbose=True):
    root = os.path.join(root, 'Teachers')
    os.makedirs(root, exist_ok=True)
    anomaly_type = ['edge', 'node']
    args.anomaly_type = anomaly_type
    Teachers = {}
    result_all = {}
    for type in anomaly_type:
        model_name = getattr(args, f'{type}_T')
        save_T = os.path.join(root, teacher_checkpoint_name(args, iter, type, model_name))
        existing_T = find_teacher_checkpoint(root, args, iter, type, model_name)
        if existing_T is not None:
            if verbose:
                print(f'Load existing {type} teacher: {existing_T}')
            T = torch.load(existing_T, map_location=args.device)
            if existing_T != save_T:
                torch.save(T, save_T)
        else:
            T = train_single_task(Dataset, args, type, model_name)
            torch.save(T, save_T)
        T.eval()
        Teachers[f'{type}'] = T
        test_result = test_single_task(Dataset, Teachers[type], type, args, model_name, verbose)
        result_all[type] = test_result

    if verbose:
        print(f'Finish Looding Teachers For {anomaly_type} Level Anomaly Detection')
    return Teachers, result_all


def train_single_task(Dataset, args, task_type, model_name, verbose=True):
    g = Dataset.dataset
    num_features = g.ndata['feature'].shape[1]

    if task_type == 'node':
        num_classes = len(torch.unique(g.ndata['node_label']))
        train_mask, val_mask, test_mask = Dataset.train_mask_node, Dataset.val_mask_node, Dataset.test_mask_node
        labels = g.ndata['node_label'].to(args.device)
        model = globals()[model_name](in_feats=num_features, h_feats=args.hidden_dim, num_classes=num_classes)
    else:
        num_classes = len(torch.unique(g.edata['edge_label']))
        train_mask, val_mask, test_mask = Dataset.train_mask_edge, Dataset.val_mask_edge, Dataset.test_mask_edge
        labels = g.edata['edge_label'].to(args.device)
        model = globals()[f'{model_name}_Edge'](in_feats=num_features, h_feats=args.hidden_dim, num_classes=num_classes)

    T = model.to(args.device)
    if model_name == 'UA2':
        gg, newg = preprocess_data(g)
        gg = gg.to(args.device)
        newg = newg.to(args.device)

    g = g.to(args.device)

    optimizer = torch.optim.AdamW(T.parameters(), lr=args.teacher_lr, weight_decay=args.weight_decay)
    gt_labels = labels[train_mask]
    unique_labels, counts = torch.unique(gt_labels, return_counts=True)
    total_samples = len(gt_labels)
    class_weights = total_samples / (len(unique_labels) * counts.float())
    weight_tensor = torch.zeros(2, device=gt_labels.device)
    weight_tensor[unique_labels] = class_weights
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    best_val_auroc = 0.0
    best_T = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        T.train()
        optimizer.zero_grad()
        if model_name == 'UA2':
            logits, _ = T(g, gg, newg)
        else:
            logits, _ = T(g)
        loss = criterion(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()

        T.eval()
        with torch.no_grad():
            if model_name == 'UA2':
                logits, emb = T(g, gg, newg)
            else:
                logits, _ = T(g)
            val_probs = torch.softmax(logits[val_mask], dim=1)[:, 1]
            val_auroc = torch.tensor(roc_auc_score(labels[val_mask].cpu(), val_probs.cpu()))

            test_probs = torch.softmax(logits[test_mask], dim=1)[:, 1]
            test_auroc = torch.tensor(roc_auc_score(labels[test_mask].cpu(), test_probs.cpu()))
            if verbose:
                print(f'Epoch {epoch}, Loss: {loss:.4f}, Val AUROC: {val_auroc:.4f}, Test AUROC: {test_auroc:.4f}')

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_T = deepcopy(T.state_dict())
                best_test_auroc = test_auroc
                best_epoch = epoch
                patience_counter = 0
                if model_name == 'UA2':
                    gg, newg = up_data(g, emb)
                    gg = gg.to(args.device)
                    newg = newg.to(args.device)
                    T.gg = deepcopy(gg)
                    T.newg = deepcopy(newg)
            else:
                patience_counter += 1

        if patience_counter >= args.patience:
            if verbose:
                print(f'{task_type} teacher early stopping at epoch {epoch + 1}')
            break

    T.load_state_dict(best_T)
    if verbose:
        print(f'Best {task_type.capitalize()} Teacher: epoch {best_epoch}, Val AUROC: {best_val_auroc:.4f}, Test AUROC: {best_test_auroc:.4f}')
    T.eval()
    return T


def test_single_task(Dataset, T, task_type, args, base, verbose):
    g = Dataset.dataset
    g = g.to(args.device)
    if task_type == 'node':
        train_mask, val_mask, test_mask = Dataset.train_mask_node, Dataset.val_mask_node, Dataset.test_mask_node
        labels = g.ndata['node_label']
    else:
        train_mask, val_mask, test_mask = Dataset.train_mask_edge, Dataset.val_mask_edge, Dataset.test_mask_edge
        labels = g.edata['edge_label']
    T.eval()
    with torch.no_grad():
        if base == 'UA2':
            gg, newg = T.gg, T.newg
            logits, _ = T(g, gg, newg)
        else:
            logits, _ = T(g)
        test_probs = torch.softmax(logits[test_mask], dim=1)[:, 1]
        test_auroc = torch.tensor(roc_auc_score(labels[test_mask].cpu(), test_probs.cpu()))
        if verbose:
            print(f'{task_type} Test AUROC: {test_auroc:.4f}')
    return test_auroc
