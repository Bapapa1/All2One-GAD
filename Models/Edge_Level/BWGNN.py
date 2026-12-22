import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
import sympy
import scipy



class PolyConv(nn.Module):
    def __init__(self,
                 in_dim,
                 out_feats,
                 theta,
                 activation=F.leaky_relu,
                 lin=False,
                 bias=False):
        super(PolyConv, self).__init__()
        self._theta = theta
        self._k = len(self._theta)
        self._in_dim = in_dim
        self._out_feats = out_feats
        self.activation = activation
        self.linear = nn.Linear(in_dim, out_feats, bias)
        self.lin = lin


    def forward(self, graph, feat):
        def unnLaplacian(feat, D_invsqrt, graph):
            """ Operation Feat * D^-1/2 A D^-1/2 """
            graph.ndata['h'] = feat * D_invsqrt
            graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
            return feat - graph.ndata.pop('h') * D_invsqrt

        with graph.local_scope():
            D_invsqrt = torch.pow(graph.in_degrees().float().clamp(
                min=1), -0.5).unsqueeze(-1).to(feat.device)
            h = self._theta[0]*feat
            for k in range(1, self._k):
                feat = unnLaplacian(feat, D_invsqrt, graph)
                h += self._theta[k]*feat
        if self.lin:
            h = self.linear(h)
            h = self.activation(h)
        return h



def calculate_theta2(d):
    thetas = []
    x = sympy.symbols('x')
    for i in range(d+1):
        f = sympy.poly((x/2) ** i * (1 - x/2) ** (d-i) / (scipy.special.beta(i+1, d+1-i)))
        coeff = f.all_coeffs()
        inv_coeff = []
        for i in range(d+1):
            inv_coeff.append(float(coeff[d-i]))
        thetas.append(inv_coeff)
    return thetas

class BWGNN_Edge(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, d=2):
        super(BWGNN_Edge, self).__init__()

        self.thetas = calculate_theta2(d=d)
        self.conv = nn.ModuleList()
        for i in range(len(self.thetas)):
            self.conv.append(PolyConv(h_feats, h_feats, self.thetas[i], lin=False))

        self.linear = nn.Linear(in_feats, h_feats)
        self.linear2 = nn.Linear(h_feats, h_feats)
        self.linear3 = nn.Linear(h_feats *len(self.conv), h_feats)

        # Edge prediction layers
        self.edge_linear1 = nn.Linear(h_feats * 2, h_feats)
        self.edge_linear2 = nn.Linear(h_feats, num_classes)

        self.act = nn.ReLU()
        self.d = d

    def forward(self, graph,tsne=False):
        in_feat = graph.ndata['feature']
        h = self.linear(in_feat)
        h = self.act(h)
        h = self.linear2(h)
        h = self.act(h)

        h_final = torch.zeros([len(in_feat), 0]).to(h.device)
        for conv in self.conv:
            h0 = conv(graph, h)
            h_final = torch.cat([h_final, h0], -1)

        node_embeddings = self.linear3(h_final)
        embeddings = self.act(node_embeddings)

        # Get edge embeddings by concatenating source and target node embeddings
        src, dst = graph.edges()
        src_embeddings = embeddings[src]
        dst_embeddings = embeddings[dst]
        edge_embeddings = torch.cat([src_embeddings, dst_embeddings], dim=1)


        # Edge prediction
        edge_embeddings = self.edge_linear1(edge_embeddings)


        edge_pred = self.act(edge_embeddings)
        edge_pred = self.edge_linear2(edge_pred)
        if tsne:
            return edge_pred,edge_embeddings

        return edge_pred,node_embeddings
