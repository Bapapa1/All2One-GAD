# All2One-GAD

This repository provides the **single-graph implementation of All2One-GAD**, including the pipeline for unified **node-level** and **edge-level** anomaly detection.

**The currently released code is a partial technical route extracted from the complete implementation.** The complete source code of All2One-GAD, supporting unified node-level, edge-level, and graph-level anomaly detection, will be publicly released upon acceptance of the manuscript.

## Overview

All2One-GAD trains task-specific teachers and then distills them into one student model that jointly detects node anomalies and edge anomalies on a single graph.

The pipeline has three stages:

1. Load a single-graph dataset.
2. Train a node teacher and an edge teacher.
3. Train a multi-task student with classification loss, teacher-head loss, and knowledge distillation.

Supported datasets: `reddit`, `weibo`, `amazon`, `yelp`, `tolokers`, `questions`, `tfinance`.

Supported models:

| Role | Choices | Default |
| --- | --- | --- |
| Node teacher | `BWGNN`, `UA2` | `BWGNN` |
| Edge teacher | `BWGNN`, `UA2` | `BWGNN` |
| Student | `GCN`, `BWGNN`, `UA2` | `GCN` |

## Installation

The code was tested with Python 3.10, PyTorch 2.2.1, and DGL 2.4.0.

```bash
conda create -n all2one python=3.10
conda activate all2one
pip install torch dgl
pip install -r requirements.txt
```

Install the CUDA builds of PyTorch and DGL that match your GPU driver. If CUDA is unavailable, the program falls back to CPU.

## Datasets

Place each raw graph at `Dataset/ori/<dataset_name>` as a DGL graph saved by `dgl.save_graphs`. The file name has no extension. The graph must contain:

- `ndata['feature']`: node features
- `ndata['label']`: binary node anomaly labels (`0` normal, `1` anomaly)

Example layout:

```text
Dataset/ori/reddit
Dataset/ori/weibo
```

On the first run of a dataset, the loader generates edge anomaly labels from the endpoint node labels, following the UniGAD construction, and caches the processed graph to `Dataset/Process/<dataset_name>`. Later runs reuse this cache.

## Quick start

```bash
python main.py \
  --dataset reddit \
  --student_name GCN \
  --seed 42 \
  --lr 0.01 \
  --epochs 400 \
  --patience 100
```

- `--dataset`: dataset name
- `--student_name`: student backbone
- `--seed`: seed for teachers and the student
- `--lr`: learning rate
- `--epochs`: maximum training epochs
- `--patience`: early-stopping patience

To sweep the default datasets, students, seeds, and hyperparameters:

```bash
bash run_sweep.sh
```

## Load checkpoints

Load one seed:

```bash
python load_CP.py \
  --dataset reddit \
  --student_name BWGNN \
  --seed 42
```

Load seeds `22`, `42`, and `50` and print the multi-seed average:

```bash
python load_CP.py \
  --dataset reddit \
  --student_name BWGNN
```

## Outputs

Each training run prints teacher and student test AUROC for the node and edge tasks.

## Command-line arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset` | `tfinance` | single-graph dataset name |
| `--seed` | `42` | seed for teachers and the student |
| `--device` | `cuda` | training device |
| `--node_T` | `BWGNN` | node teacher |
| `--edge_T` | `BWGNN` | edge teacher |
| `--student_name` | `GCN` | student backbone |
| `--epochs` | `400` | maximum training epochs |
| `--patience` | `100` | early-stopping patience for teachers and the student |
| `--hidden_dim` | `32` | hidden dimension |
| `--lr` | `0.01` | student learning rate; also the teacher learning rate unless `--teacher_lr` is set |
| `--teacher_lr` | `None` | teacher learning rate and teacher checkpoint key |
| `--weight_decay` | `1e-8` | AdamW weight decay |
| `--times` | `1` | number of repeated runs |
| `--metric` | `AUROC` | student early-stopping metric: `AUROC` or `loss` |
| `--lamaT` | `1.0` | weight of the teacher-head classification loss |
| `--lamaD` | `1.0` | weight of the distillation loss |
| `--temperature` | `1.0` | distillation temperature |
| `--dropout` | `0.2` | student dropout |
| `--score_init` | `0.0` | joint-score initialization; `-1` disables the joint score |
| `--re_train` | `false` | retrain the student; matching teachers are still reused |

Teachers always early-stop on validation AUROC. `--metric` only changes student model selection: `AUROC` keeps the checkpoint with the best average validation AUROC, and `loss` keeps the checkpoint with the lowest average validation loss.

## Training details

- Optimizer: AdamW
- Teacher loss: class-weighted cross entropy
- Student loss: student classification loss + `lamaT` × teacher-head classification loss + `lamaD` × KL distillation loss
- Evaluation metric: test AUROC

## Citation

If you use this code, please cite the All2One-GAD paper. The bibliographic information will be updated after publication.

## Repository structure

```text
.
├── main.py                      # train teachers and the student, then evaluate
├── load_CP.py                   # load released checkpoints and print AUROC
├── requirements.txt             # Python package dependencies
├── run_sweep.sh                 # sweep datasets, students, seeds, score_init, and dropout
├── Dataset/
│   ├── dataset_process.py       # load graphs and generate edge anomaly labels
│   ├── ori/                     # raw DGL graphs, including reddit and weibo
│   └── Process/                 # cached graphs with generated edge labels
├── Models/
│   ├── Node_Level/
│   │   ├── BWGNN.py             # node-level BWGNN teacher
│   │   ├── GCN.py               # GCN student backbone
│   │   └── UA2.py               # node-level UA2 teacher and student backbone
│   ├── Edge_Level/
│   │   ├── BWGNN.py             # edge-level BWGNN teacher
│   │   └── UA2.py               # edge-level UA2 teacher
│   └── MSD/
│       ├── backbone.py          # BWGNN backbone used by the student
│       └── MSDGNN.py            # unified student for node and edge detection
├── Utiles/
│   ├── Teachers_Train.py        # train, reuse, and test node and edge teachers
│   ├── MSD_Train.py             # train and test the student model
│   ├── tools.py                 # set random seeds
│   └── unKnn.py                 # kNN graph construction for UA2
└── Results/                     # released checkpoints and result tables
```
