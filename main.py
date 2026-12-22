import argparse
from Dataset.dataset_process import load_dataset, SINGLE_GRAPH_DATASETS
import torch
from Utiles.MSD_Train import Train_MSD_single, Test_MSD
from Utiles.Teachers_Train import get_teachers
from Utiles.tools import set_seed
import os
import csv
from datetime import datetime
from copy import deepcopy
import warnings
warnings.filterwarnings('ignore')


def get_args():
    parser = argparse.ArgumentParser(description='All2One-Single: multi-task GAD on single-graph datasets')
    parser.add_argument('--dataset', type=str, default='tfinance',
                        choices=SINGLE_GRAPH_DATASETS,
                        help='single-graph dataset name')
    parser.add_argument('--seed', type=int, default=42,
                        help='training seed for the split, teachers, and MSD')
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--node_T', type=str, default='BWGNN', choices=['BWGNN', 'UA2'])
    parser.add_argument('--edge_T', type=str, default='BWGNN', choices=['BWGNN', 'UA2'])

    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--hidden_dim', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.01, help='student learning rate; also the teacher learning rate unless --teacher_lr is set')
    parser.add_argument('--teacher_lr', type=float, default=None, help='teacher learning rate and teacher checkpoint key; default follows --lr')
    parser.add_argument('--weight_decay', type=float, default=1e-8)
    parser.add_argument('--times', type=int, default=1)

    parser.add_argument('--student_name', type=str, default='GCN', choices=['GCN', 'BWGNN', 'UA2'])
    parser.add_argument('--metric', type=str, default='AUROC', choices=['AUROC', 'loss'])
    parser.add_argument('--patience', type=int, default=100, help='early-stopping patience for teachers and the student')
    parser.add_argument('--lamaT', type=float, default=1.0, help='weight for teacher-head classification loss')
    parser.add_argument('--lamaD', type=float, default=1.0, help='weight for KD loss')
    parser.add_argument('--score_init', type=float, default=0.0, help='-1: no joint score; >=0: score init')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--re_train', action='store_true', default=False,
                        help='retrain the student; teachers are reused when seed, teacher lr, epochs, patience, and hidden_dim match')

    args = parser.parse_args()
    if args.teacher_lr is None:
        args.teacher_lr = args.lr
    args.device = torch.device(args.device) if torch.cuda.is_available() else torch.device('cpu')
    return args


def save_results_csv(args, all_results, all_T_result, save_dir):
    """Save experiment results to a CSV file, appending if it already exists."""
    csv_path = os.path.join(save_dir, 'results.csv')
    file_exists = os.path.exists(csv_path)

    tasks = list(all_results[0].keys())

    header_fields = ['timestamp', 'dataset', 'student_name', 'score_init', 'lr',
                     'epochs', 'times', 'patience', 'lamaT', 'lamaD',
                     'temperature', 'dropout', 'hidden_dim']
    for task in tasks:
        header_fields.extend([
            f'T_{task}_avg', f'T_{task}_std',
            f'MSD_{task}_avg', f'MSD_{task}_std',
        ])

    row = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': args.dataset,
        'student_name': args.student_name,
        'score_init': args.score_init,
        'lr': args.lr,
        'epochs': args.epochs,
        'times': args.times,
        'patience': args.patience,
        'lamaT': args.lamaT,
        'lamaD': args.lamaD,
        'temperature': args.temperature,
        'dropout': args.dropout,
        'hidden_dim': args.hidden_dim,
    }
    for task in tasks:
        T_values = [r[task] for r in all_T_result]
        S_values = [r[task] for r in all_results]
        row[f'T_{task}_avg'] = f'{sum(T_values) / len(T_values):.4f}'
        row[f'T_{task}_std'] = f'{torch.tensor(T_values).std().item():.4f}'
        row[f'MSD_{task}_avg'] = f'{sum(S_values) / len(S_values):.4f}'
        row[f'MSD_{task}_std'] = f'{torch.tensor(S_values).std().item():.4f}'

    if file_exists:
        with open(csv_path, newline='') as f:
            header_fields = next(csv.reader(f))
        # Older results.csv files still have an lr_T column copied from lr.
        row['lr_T'] = args.teacher_lr

    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header_fields, extrasaction='ignore')
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f'Results saved to {csv_path}')


if __name__ == "__main__":
    args = get_args()

    # Split, teachers, and MSD all use --seed.
    set_seed(args.seed)
    Dataset = load_dataset(args, verbose=True)
    print(f'Teacher seed: {args.seed}; MSD seed: {args.seed}; metric: {args.metric}; lr: {args.lr}; teacher_lr: {args.teacher_lr}')

    save_root = f'Results/{args.dataset}'
    os.makedirs(save_root, exist_ok=True)

    exp_tag = f'{args.student_name}_si{args.score_init}_lr{args.lr}_seed{args.seed}'
    model_dir = os.path.join(save_root, args.student_name, exp_tag)
    os.makedirs(model_dir, exist_ok=True)

    all_results = []
    all_T_result = []
    for iter in range(args.times):
        set_seed(args.seed)
        Teachers, T_result = get_teachers(args, Dataset, save_root, iter, verbose=True)
        all_T_result.append(T_result)

        torch.cuda.empty_cache()

        set_seed(args.seed)
        MSD_name = f'MSD_{args.student_name}_{args.score_init}_seed{args.seed}_{iter}_{args.lamaD}_{args.lamaT}.pt'
        MSD_path = os.path.join(model_dir, MSD_name)
        if os.path.exists(MSD_path) and not args.re_train:
            print(f'MSD model MSD_{args.student_name} already exists, skip training.')
            checkpoint = torch.load(MSD_path, map_location=args.device)
            best_MSD = checkpoint['best_MSD'] if isinstance(checkpoint, dict) else checkpoint
            test_aurocs = Test_MSD(args, best_MSD, deepcopy(Dataset))
        else:
            best_MSD = Train_MSD_single(args, Teachers, deepcopy(Dataset))
            test_aurocs = Test_MSD(args, best_MSD, deepcopy(Dataset))
            torch.save({'best_MSD': best_MSD, 'args': args}, MSD_path)
        all_results.append(test_aurocs)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f'=================Average Results Over {args.times} runs =================')
    for task in all_results[0].keys():
        T_values = [result[task] for result in all_T_result]
        avg_Tvalue = sum(T_values) / len(T_values)
        std_Tvalue = torch.tensor(T_values).std().item()
        print(f' Teachers {task}: avg: {avg_Tvalue:.4f}  std: {std_Tvalue:.4f}')

        task_values = [result[task] for result in all_results]
        avg_value = sum(task_values) / len(task_values)
        std_value = torch.tensor(task_values).std().item()
        print(f' MSD {task}: avg: {avg_value:.4f}  std: {std_value:.4f}')
        print('-------------------------------------------------------------------------')

    result_dir = os.path.join(save_root, args.student_name)
    os.makedirs(result_dir, exist_ok=True)
    save_results_csv(args, all_results, all_T_result, result_dir)
