import argparse
import os
from copy import deepcopy
from types import SimpleNamespace

import torch

from Dataset.dataset_process import SINGLE_GRAPH_DATASETS, load_dataset
from Utiles.MSD_Train import Test_MSD
from Utiles.Teachers_Train import teacher_checkpoint_name, test_single_task
from Utiles.tools import set_seed

DEFAULT_SEEDS = [22, 42, 50]
RELEASED = {
    ('reddit', 'BWGNN'): {'score_init': 1.0, 'dropout': 0.3, 'lamaT': 0.8, 'lamaD': 0.8},
    ('reddit', 'GCN'): {'score_init': 0.5, 'dropout': 0.5, 'lamaT': 0.0, 'lamaD': 0.5},
    ('weibo', 'BWGNN'): {'score_init': 0.5, 'dropout': 0.5, 'lamaT': 0.5, 'lamaD': 0.8},
    ('weibo', 'GCN'): {'score_init': 0.0, 'dropout': 0.0, 'lamaT': 1.0, 'lamaD': 1.0},
}


def get_args():
    parser = argparse.ArgumentParser(description='Load released All2One-GAD checkpoints')
    parser.add_argument('--dataset', type=str, default='reddit', choices=SINGLE_GRAPH_DATASETS)
    parser.add_argument('--student_name', type=str, default='BWGNN', choices=['GCN', 'BWGNN', 'UA2'])
    parser.add_argument('--seed', type=int, default=None, help='evaluate one seed; default evaluates 22, 42, and 50')
    return parser.parse_args()


def build_run_args(cli_args, seed):
    key = (cli_args.dataset, cli_args.student_name)
    if key not in RELEASED:
        raise ValueError(f'No released checkpoint for {cli_args.dataset} / {cli_args.student_name}.')
    cfg = RELEASED[key]
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    return SimpleNamespace(
        dataset=cli_args.dataset,
        student_name=cli_args.student_name,
        seed=seed,
        device=device,
        node_T='BWGNN',
        edge_T='BWGNN',
        epochs=400,
        hidden_dim=32,
        lr=0.01,
        teacher_lr=0.01,
        patience=100,
        score_init=cfg['score_init'],
        dropout=cfg['dropout'],
        lamaT=cfg['lamaT'],
        lamaD=cfg['lamaD'],
        anomaly_type=['edge', 'node'],
    )


def load_teachers(args, dataset, save_root, iteration=0):
    teacher_root = os.path.join(save_root, 'Teachers')
    teachers = {}
    teacher_results = {}
    for task in args.anomaly_type:
        model_name = getattr(args, f'{task}_T')
        checkpoint = os.path.join(
            teacher_root,
            teacher_checkpoint_name(args, iteration, task, model_name),
        )
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f'Missing {task} teacher checkpoint for seed {args.seed}.')
        teacher = torch.load(checkpoint, map_location=args.device)
        teacher.eval()
        teachers[task] = teacher
        teacher_results[task] = float(
            test_single_task(dataset, teacher, task, args, model_name, verbose=False)
        )
    return teachers, teacher_results


def load_student(args, save_root, iteration=0):
    exp_tag = f'{args.student_name}_si{args.score_init}_lr{args.lr}_seed{args.seed}'
    checkpoint = os.path.join(
        save_root,
        args.student_name,
        exp_tag,
        f'MSD_{args.student_name}_{args.score_init}_seed{args.seed}_{iteration}_{args.lamaD}_{args.lamaT}.pt',
    )
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f'Missing student checkpoint for seed {args.seed}.')
    payload = torch.load(checkpoint, map_location=args.device)
    model = payload['best_MSD'] if isinstance(payload, dict) else payload
    model.eval()
    return model


def evaluate_seed(cli_args, seed):
    args = build_run_args(cli_args, seed)
    set_seed(seed)
    dataset = load_dataset(args, verbose=False)
    save_root = f'Results/{args.dataset}'
    _, teacher_results = load_teachers(args, dataset, save_root)
    student = load_student(args, save_root)
    student_results = Test_MSD(args, student, deepcopy(dataset))
    return {
        'seed': seed,
        'T_node': teacher_results['node'],
        'T_edge': teacher_results['edge'],
        'MSD_node': float(student_results['node']),
        'MSD_edge': float(student_results['edge']),
    }


def print_table(cli_args, rows):
    print(f'{cli_args.dataset} {cli_args.student_name}')
    print(f'{"seed":>6} {"T_node":>8} {"T_edge":>8} {"MSD_node":>9} {"MSD_edge":>9}')
    for row in rows:
        print(
            f'{row["seed"]:6d} {row["T_node"]:8.4f} {row["T_edge"]:8.4f} '
            f'{row["MSD_node"]:9.4f} {row["MSD_edge"]:9.4f}'
        )
    n = len(rows)
    print(
        f'{"avg":>6} '
        f'{sum(r["T_node"] for r in rows) / n:8.4f} '
        f'{sum(r["T_edge"] for r in rows) / n:8.4f} '
        f'{sum(r["MSD_node"] for r in rows) / n:9.4f} '
        f'{sum(r["MSD_edge"] for r in rows) / n:9.4f}'
    )


if __name__ == '__main__':
    cli_args = get_args()
    seeds = [cli_args.seed] if cli_args.seed is not None else DEFAULT_SEEDS
    rows = [evaluate_seed(cli_args, seed) for seed in seeds]
    print_table(cli_args, rows)
