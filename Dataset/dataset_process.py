"""
Single-graph anomaly dataset loader.
Generates edge anomaly labels following the UniGAD construction.
"""
import os
import dgl
from dgl.data.utils import load_graphs, save_graphs
import torch
from sklearn.model_selection import train_test_split


SINGLE_GRAPH_DATASETS = [
    'reddit', 'weibo', 'amazon', 'yelp', 'tolokers', 'questions', 'tfinance',
]


class Single_graph_Dataset:
    def __init__(self, name='tfinance', root='Dataset', seed=42, verbose=True):
        self.dataset_path = os.path.join(root, 'Process', name)
        self.name = name
        self.ROOT_SEED = seed
        if not os.path.exists(os.path.join(root, 'Process')) or not os.path.exists(self.dataset_path):
            os.makedirs(os.path.join(root, 'Process'), exist_ok=True)
            print('---------- Anomaly edge labels being generated and processed ----------')
            self.edge_label_generate(root, name)
        self.dataset = load_graphs(self.dataset_path)[0][0]
        self.prepare_dataset()
        if verbose:
            self.count_anomaly_edges(self.dataset)

    def edge_label_generate(self, root, name):
        ori_path = os.path.join(root, 'ori', name)
        graph = load_graphs(ori_path)[0][0]
        graph.ndata['feature'] = graph.ndata['feature'].float()
        graph.ndata['node_label'] = graph.ndata['label'].long()

        node_labels = graph.ndata['node_label']
        src_nodes, dst_nodes = graph.edges()
        src_labels = node_labels[src_nodes]
        dst_labels = node_labels[dst_nodes]
        edge_probabilty = (src_labels + dst_labels) / 2.0

        binary_edge_labels = torch.bernoulli(edge_probabilty).long()
        graph.edata['edge_label'] = binary_edge_labels
        self.count_anomaly_edges(graph)

        save_graphs(self.dataset_path, [graph])
        print(f"Graph with anomaly edge labels saved to: {self.dataset_path}")
        return

    def count_anomaly_edges(self, graph):
        edge_labels = graph.edata['edge_label']
        unique_values, counts = torch.unique(edge_labels, return_counts=True)
        a, b = counts[-1].item(), sum(counts).item()
        print(f"Anomaly Edge label statistics for {self.name}: {a}/{b} = {round(a / b, 4) * 100} %")

    def prepare_dataset(self):
        train_ratio, val_ratio = [0.4, 0.2]
        if self.name in ['tolokers', 'questions']:
            train_ratio, val_ratio = 0.5, 0.25
        if self.name in ['uni-tsocial', 'tsocial', 'tfinance', 'reddit', 'weibo']:
            train_ratio, val_ratio = 0.4, 0.2
        if self.name in ['amazon', 'yelp']:
            train_ratio, val_ratio = 0.7, 0.1

        ori_graph = self.dataset
        node_indexs = list(range(ori_graph.num_nodes()))
        node_labels = self.dataset.ndata['node_label']

        idx_train, idx_rest, y_train, y_rest = train_test_split(
            node_indexs, node_labels, stratify=node_labels,
            train_size=train_ratio, random_state=self.ROOT_SEED, shuffle=True)
        idx_valid, idx_test, y_valid, y_test = train_test_split(
            idx_rest, y_rest, stratify=y_rest,
            train_size=val_ratio / (1 - train_ratio),
            random_state=self.ROOT_SEED, shuffle=True)

        self.train_mask_node = torch.tensor(idx_train).long()
        self.val_mask_node = torch.tensor(idx_valid).long()
        self.test_mask_node = torch.tensor(idx_test).long()

        train_graph_tmp = dgl.node_subgraph(ori_graph, idx_train, store_ids=True)
        val_graph_tmp = dgl.node_subgraph(ori_graph, idx_valid, store_ids=True)
        test_graph_tmp = dgl.node_subgraph(ori_graph, idx_test, store_ids=True)
        self.train_mask_edge = train_graph_tmp.edata[dgl.EID]
        self.val_mask_edge = val_graph_tmp.edata[dgl.EID]
        self.test_mask_edge = test_graph_tmp.edata[dgl.EID]

        num_node_classes = len(torch.unique(node_labels))
        node_onehot = torch.nn.functional.one_hot(node_labels, num_classes=num_node_classes).float()
        self.dataset.ndata['node_onehot'] = node_onehot

        edge_labels = self.dataset.edata['edge_label']
        num_edge_classes = len(torch.unique(edge_labels))
        edge_onehot = torch.nn.functional.one_hot(edge_labels, num_classes=num_edge_classes).float()
        self.dataset.edata['edge_onehot'] = edge_onehot

        src_nodes, dst_nodes = self.dataset.edges()
        node_edge_features = torch.zeros(self.dataset.num_nodes(), num_edge_classes)
        node_edge_features.index_add_(0, src_nodes, edge_onehot)
        node_edge_features.index_add_(0, dst_nodes, edge_onehot)
        mask = node_edge_features[:, 1] >= 1
        node_edge_features[mask] = torch.tensor([0., 1.])
        node_edge_features[~mask] = torch.tensor([1., 0.])
        self.dataset.ndata['node_edge_onehot'] = node_edge_features
        return


def load_dataset(args, verbose=True):
    name = args.dataset
    if name not in SINGLE_GRAPH_DATASETS:
        raise IOError(
            f'Unsupported dataset "{name}". '
            f'All2One-Single only supports single-graph datasets: {SINGLE_GRAPH_DATASETS}'
        )
    return Single_graph_Dataset(name, root='Dataset', seed=args.seed, verbose=verbose)


if __name__ == '__main__':
    data = Single_graph_Dataset(name='tfinance', root='Dataset', seed=42)
    data.prepare_dataset()
