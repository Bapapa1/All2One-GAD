import torch
import torch.nn as nn
from Models.MSD.backbone import BWGNN
from Models.Node_Level.UA2 import UA2
from Models.Node_Level.GCN import GCN
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F


class label_guaid(nn.Module):
    """Label-guided attention using Linear Attention with ELU+1 kernel.

    Complexity: O(N * d^2) instead of O(N^2 * d) for standard attention,
    where N = number of nodes, d = feature dimension.
    """
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.dropout = dropout
        self.Q_mlp = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.K_mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.V_mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )

    @staticmethod
    def _kernel(x):
        return F.elu(x) + 1

    def forward(self, features, label_onehot):
        label_onehot = label_onehot.to(features)
        Q = self._kernel(self.Q_mlp(label_onehot))
        K = self._kernel(self.K_mlp(features))
        V = self.V_mlp(features)

        KV = K.t() @ V
        Z = K.sum(dim=0, keepdim=True)
        normalizer = Q @ Z.t() + 1e-6
        guaid_features = (Q @ KV) / normalizer

        guaid_features = F.dropout(guaid_features, p=self.dropout, training=self.training)
        return guaid_features


class MSDGNN(nn.Module):
    def __init__(self, args, Teachers, Dataset, num_feature):
        super().__init__()
        self.temperature = args.temperature
        self.lamaT = args.lamaT
        self.lamaD = args.lamaD

        self.device = args.device
        self.args = args
        self.use_MK = getattr(args, 'use_MK', True)
        self.Teachers = Teachers
        self.Dataset = Dataset

        self.train_mask = {
            'node': self.Dataset.train_mask_node.to(args.device),
            'edge': self.Dataset.train_mask_edge.to(args.device),
        }
        self.val_mask = {
            'node': self.Dataset.val_mask_node.to(args.device),
            'edge': self.Dataset.val_mask_edge.to(args.device),
        }
        self.test_mask = {
            'node': self.Dataset.test_mask_node.to(args.device),
            'edge': self.Dataset.test_mask_edge.to(args.device),
        }
        self.GT_label = {
            'node': self.Dataset.dataset.ndata['node_label'].to(args.device),
            'edge': self.Dataset.dataset.edata['edge_label'].to(args.device),
        }
        self.onehot = {
            'node_onehot': self.Dataset.dataset.ndata['node_onehot'].to(args.device),
            'edge_onehot': self.Dataset.dataset.ndata['node_edge_onehot'].to(args.device),
        }

        self.T_head = nn.ModuleDict()
        self.S_head = nn.ModuleDict()
        self.Guaid = nn.ModuleDict()
        self.T_adapt = nn.ModuleDict()
        self.score_weight = nn.ParameterDict()

        for type in args.anomaly_type:
            self.T_adapt[type] = nn.Sequential(
                nn.Linear(args.hidden_dim, args.hidden_dim),
                nn.ReLU(),
                nn.Linear(args.hidden_dim, args.hidden_dim)
            )
            if type in ['node']:
                head_in_dim = args.hidden_dim
            elif type in ['edge']:
                head_in_dim = args.hidden_dim * 2

            guaid_dim = args.hidden_dim * len(args.anomaly_type)

            if self.args.score_init != -1:
                self.score_weight[type] = nn.Parameter(torch.FloatTensor([self.args.score_init]))
            self.Guaid[type] = label_guaid(guaid_dim, args.hidden_dim, args.dropout)

            self.T_head[type] = nn.Sequential(
                nn.Linear(head_in_dim, args.hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(args.hidden_dim * 2, 2)
            )
            self.S_head[type] = nn.Sequential(
                nn.Linear(head_in_dim, args.hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(args.hidden_dim * 2, 2)
            )

        self.student_name = args.student_name
        self.student = globals()[args.student_name](num_feature, args.hidden_dim, student=True)

    def initialization(self):
        for type in self.args.anomaly_type:
            for module in [self.T_head[type], self.S_head[type]]:
                for layer in module:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)

    def forward(self, g, onehot=None, gg=None, newg=None, read=False):
        edges = g.edges()
        num_node = g.num_nodes()
        self.read = read
        T_pred_logist = None
        T_pred_score = None
        T_guaid = None
        log_T_guaid = None
        if self.training and self.use_MK:
            embed_full = {}
            for type, T in self.Teachers.items():
                T.eval()
                model_name = getattr(self.args, f'{type}_T')
                with torch.no_grad():
                    if model_name == 'UA2':
                        gg, newg = T.gg, T.newg
                        _, embed = T(g, gg, newg)
                    else:
                        _, embed = T(g)
                    embed_full[type] = embed

            for type_name in embed_full:
                h = embed_full[type_name]
                embed_full[type_name] = h + self.T_adapt[type_name](h)

            T_pred_logist, T_guaid, log_T_guaid = self.label_guaid(embed_full, onehot, g)
            T_pred_score = self.Score_result(T_pred_logist, edges, num_node)

        if self.student_name == 'UA2':
            student_map = self.student(g, gg, newg)
        else:
            student_map = self.student(g)
        S_pred_logist = {}
        S_hidden = {}
        for type_name in self.args.anomaly_type:
            S_logist, S_emb = self.get_result(student_map, g, prase=f'S-{type_name}')
            S_pred_logist[type_name] = S_logist
            S_hidden[type_name] = S_emb

        S_pred_score = self.Score_result(S_pred_logist, edges, num_node)
        return T_guaid, log_T_guaid, T_pred_logist, S_pred_logist, T_pred_score, S_pred_score, S_hidden

    def label_guaid(self, embed_full, onehot, graph):
        node_embed = embed_full['node']
        edge_embed = embed_full['edge']
        combined_embed = torch.cat([node_embed, edge_embed], dim=1)

        T_pred_logist = {}
        T_guaid = {}
        log_T_guaid = {}
        onehot = onehot if onehot is not None else self.onehot
        for type_name in self.args.anomaly_type:
            input_embed = combined_embed.clone()
            guaid_Cat = self.Guaid[type_name](input_embed, onehot[f'{type_name}_onehot'])
            T_logist, edge_embd = self.get_result(guaid_Cat, graph, prase=f'T-{type_name}')
            T_pred_logist[type_name] = T_logist
            log_T_guaid[type_name] = guaid_Cat if type_name != 'edge' else edge_embd
            T_guaid[type_name] = guaid_Cat
        return T_pred_logist, T_guaid, log_T_guaid

    def get_loss(self, T_pred_logist, S_pred_logist, T_pred_score, S_pred_score):
        CLC_S = 0.0
        CLC_T = 0.0
        Dist_loss = 0.0
        for type_name in self.args.anomaly_type:
            if type_name not in S_pred_logist.keys():
                continue
            mask = self.train_mask[type_name]
            gt_labels = self.GT_label[type_name][mask]

            unique_labels, counts = torch.unique(gt_labels, return_counts=True)
            total_samples = len(gt_labels)
            class_weights = total_samples / (len(unique_labels) * counts.float())
            weight_tensor = torch.zeros(2, device=gt_labels.device)
            weight_tensor[unique_labels] = class_weights

            CLC_S += nn.CrossEntropyLoss(weight=weight_tensor)(S_pred_score[type_name][mask], gt_labels)

            if T_pred_logist and type_name in T_pred_logist:
                if T_pred_score and type_name in T_pred_score:
                    CLC_T += nn.CrossEntropyLoss(weight=weight_tensor)(T_pred_score[type_name][mask], gt_labels)

                teacher_logits = T_pred_logist[type_name][mask]
                student_logits = S_pred_logist[type_name][mask]

                teacher_soft = torch.softmax(teacher_logits / self.temperature, dim=-1)
                student_log_soft = torch.log_softmax(student_logits / self.temperature, dim=-1)

                kd_loss = nn.KLDivLoss(reduction='batchmean')(student_log_soft, teacher_soft)
                Dist_loss += kd_loss * (self.temperature ** 2)

        total_loss = CLC_S + self.lamaT * CLC_T + self.lamaD * Dist_loss
        return total_loss

    def get_result(self, embd, graph, prase):
        prase, type_name = prase.split('-')
        head_mlp = getattr(self, f'{prase}_head')
        if type_name == 'edge':
            src, dst = graph.edges()
            src_embeddings = embd[src]
            dst_embeddings = embd[dst]
            embd = torch.cat([src_embeddings, dst_embeddings], dim=1)

        dis = head_mlp[type_name](embd)
        pred_logist = torch.softmax(dis, dim=1)

        return pred_logist, embd

    def Score_result(self, full_logist, edges, num_node):
        pred_logist = {}

        node_score = full_logist['node']
        edge_score = full_logist['edge']

        if self.args.score_init == -1:
            pred_logist['node'] = node_score
            pred_logist['edge'] = edge_score
            return pred_logist

        src_nodes, dst_nodes = edges
        node_edge_score = torch.zeros(num_node, 2).to(self.device)
        node_edge_score.index_add_(0, src_nodes, edge_score)
        node_edge_score.index_add_(0, dst_nodes, edge_score)
        node_edge_score = F.softmax(node_edge_score, -1)

        final_node_score = self.score_weight['node'] * node_score + (1 - self.score_weight['node']) * node_edge_score
        final_edge_score = node_score[src_nodes] + node_score[dst_nodes]
        final_edge_score = F.softmax(final_edge_score, -1)
        final_edge_score = final_edge_score * (1 - self.score_weight['edge']) + self.score_weight['edge'] * edge_score

        pred_logist['node'] = final_node_score
        pred_logist['edge'] = final_edge_score

        return pred_logist

    def evalution(self, pred_logist, prase='val'):
        masks = getattr(self, f'{prase}_mask')
        if len(pred_logist) == 1:
            metric = {t: {} for t in pred_logist.keys()}
        else:
            metric = {t: {} for t in self.args.anomaly_type}
        for i, type_name in enumerate(self.args.anomaly_type):
            if len(pred_logist) == 1:
                if not type_name in pred_logist.keys():
                    continue

            mask = masks[type_name]
            gt_labels = self.GT_label[type_name][mask]

            unique_labels, counts = torch.unique(gt_labels, return_counts=True)
            total_samples = len(gt_labels)
            class_weights = total_samples / (len(unique_labels) * counts.float())
            weight_tensor = torch.zeros(2, device=gt_labels.device)
            weight_tensor[unique_labels] = class_weights

            logist = pred_logist[type_name][mask]
            loss = nn.CrossEntropyLoss(weight=weight_tensor)(logist, gt_labels)
            logist = logist[:, 1]
            AUROC = torch.tensor(roc_auc_score(gt_labels.cpu().detach().numpy(), logist.cpu().detach().numpy()))
            metric[type_name]['loss'] = loss.item()
            metric[type_name]['AUROC'] = AUROC.item()
        return metric
