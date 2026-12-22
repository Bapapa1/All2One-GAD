
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes=2,student=False):
        super(GCN, self).__init__()
        num_layers=3
        self.convs = nn.ModuleList()
        self.convs.append(GraphConv(in_channels, hidden_channels, allow_zero_in_degree=True))
        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(
                GraphConv(hidden_channels, hidden_channels, allow_zero_in_degree=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        if not student:
            self.convs.append(GraphConv(hidden_channels,  num_classes, allow_zero_in_degree=True))

        self.student = student

        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, graph):
        x = graph.ndata['feature']
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(graph, x)
            x = self.bns[i](x)
            x = F.relu(x)
        if self.student:
            return x
        x = self.convs[-1](graph, x)
        return x
