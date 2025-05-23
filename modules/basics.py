import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from modules.layers import ConstCurveLinear
from torch_scatter import scatter_sum, scatter_softmax


class HyperbolicStructureLearner(nn.Module):
    def __init__(self, manifold_H, manifold_S, in_dim, hidden_dim, out_dim, dropout=0.1):
        super(HyperbolicStructureLearner, self).__init__()
        self.manifold_H = manifold_H
        self.manifold_S = manifold_S
        self.tree_agg = CrossManifoldAttention(manifold_S, manifold_H, in_dim, hidden_dim, out_dim, dropout)

    def forward(self, x_H, x_S, batch_tree):
        """
        Local Attention based on BFS tree structure inherit from a sub-graph.
        :param x_H: Hyperbolic representation of nodes
        :param batch_tree: a batch graph with tree-graphs from one graph.
        :return: New Hyperbolic representation of nodes.
        """
        num_seeds = len(batch_tree)
        node_labels = torch.arange(x_H.shape[0], device=x_H.device).repeat(num_seeds)
        x = x_H[node_labels]# A batch has 32 trees, each tree has the number of nodes as x_H's nodes 464, so x_H[node_labels] is the nodes of a batch of trees
        att_index = batch_tree.edge_index
        x = self.tree_agg(x_S[node_labels], x, x, edge_index=att_index)

        x_extend = torch.concat([x, x_H], dim=0)
        label_extend = torch.cat(
            [node_labels, torch.arange(x_H.shape[0], device=x_H.device)],
            dim=0)
        z_H = self.manifold_H.Frechet_mean(x_extend, keepdim=True, sum_idx=label_extend)
        return z_H


class SphericalStructureLearner(nn.Module):
    """
    in_dim = out_dim
    """
    def __init__(self, manifold_H, manifold_S, in_dim, hidden_dim, out_dim, dropout=0.1):
        super(SphericalStructureLearner, self).__init__()
        self.manifold_H = manifold_H
        self.manifold_S = manifold_S
        self.cycle_agg = CrossManifoldAttention(manifold_H, manifold_S, in_dim, hidden_dim, out_dim, dropout)
        # self.res_lin = nn.Linear(out_dim, out_dim)

    def forward(self, x_H, x_S, batch_cycle):
        """

        :param x_H: Hyperbolic representation of nodes
        :param x_S: Sphere representation of nodes
        :param data: a graph or mini-batched graph
        :return: New sphere representation of nodes.
        """
        # att_index = data.edge_index
        # x = self.attention_subset(x_H, x_S, x_S, edge_index=att_index)
        # z_S = self.manifold_S.expmap(x, self.manifold_S.proju(x, self.res_lin(x_S)))
        num_seeds = len(batch_cycle)
        node_labels = torch.arange(x_S.shape[0], device=x_S.device).repeat(num_seeds)
        x = x_S[node_labels]# A batch has 32 trees, each tree has the number of nodes as x_H's nodes 464, so x_H[node_labels] is the nodes of a batch of trees
        att_index = batch_cycle.edge_index
        x = self.cycle_agg(x_H[node_labels], x, x, edge_index=att_index)

        x_extend = torch.concat([x, x_S], dim=0)
        label_extend = torch.cat(
            [node_labels, torch.arange(x_S.shape[0], device=x_S.device)],
            dim=0)
        z_S = self.manifold_S.Frechet_mean(x_extend, keepdim=True, sum_idx=label_extend)

        return z_S
class EuclideanStructureLearner(nn.Module):
    def __init__(self, manifold_E, in_dim, hidden_dim, out_dim, dropout=0.1):
        super(EuclideanStructureLearner, self).__init__()
        self.manifold_E = manifold_E
        self.sequence_agg = EuclideanAttention(manifold_E, in_dim, hidden_dim, out_dim, dropout)

    def forward(self, x_E, batch_sequence):
        """
        Local Attention based on BFS tree structure inherit from a sub-graph.
        :param x_H: Hyperbolic representation of nodes
        :param batch_tree: a batch graph with tree-graphs from one graph.
        :return: New Hyperbolic representation of nodes.
        """
        num_seeds = len(batch_sequence)
        node_labels = torch.arange(x_E.shape[0], device=x_E.device).repeat(num_seeds)
        x = x_E[node_labels]# A batch has 32 trees, each tree has the number of nodes as x_H's nodes 464, so x_H[node_labels] is the nodes of a batch of trees
        att_index = batch_sequence.edge_index
        x = self.sequence_agg(x, x, x, edge_index=att_index)

        x_extend = torch.concat([x, x_E], dim=0)
        label_extend = torch.cat(
            [node_labels, torch.arange(x_E.shape[0], device=x_E.device)],
            dim=0)
        z_E = self.manifold_E.Frechet_mean(x_extend, keepdim=True, sum_idx=label_extend)
        return z_E

class CrossManifoldAttention(nn.Module):
    def __init__(self, manifold_q, manifold_k, in_dim, hidden_dim, out_dim, dropout):
        super(CrossManifoldAttention, self).__init__()
        self.manifold_q = manifold_q
        self.manifold_k = manifold_k
        self.q_lin = ConstCurveLinear(manifold_q, in_dim, hidden_dim, bias=False, dropout=dropout)
        self.k_lin = ConstCurveLinear(manifold_k, in_dim, hidden_dim, bias=False, dropout=dropout)
        self.v_lin = ConstCurveLinear(manifold_k, in_dim, hidden_dim, bias=False, dropout=dropout)
        self.scalar_map = nn.Sequential(
            nn.Linear(2 * hidden_dim, 1, bias=False),
            nn.LeakyReLU()
        )
        self.proj = ConstCurveLinear(manifold_k, hidden_dim, out_dim, bias=False, dropout=dropout)

    def forward(self, x_q, x_k, x_v, edge_index, agg_index=None):
        q = self.q_lin(x_q)
        k = self.k_lin(x_k)
        v = self.v_lin(x_v)
        src, dst = edge_index[0], edge_index[1]
        agg_index = agg_index if agg_index is not None else src

        qk = torch.cat([q[src], k[dst]], dim=-1)
        # qk= qk.to(torch.float32)
        # if qk.size(0) == 0:
        #     return torch.empty(0, device=qk.device)  # or torch.zeros(...) depending on downstream
        # assert qk.size(0) > 0, "qk is empty!"
        score = self.scalar_map(qk).squeeze(-1)
        score = scatter_softmax(score, src, dim=-1)

        out = scatter_sum(score.unsqueeze(1) * v[dst], agg_index, dim=0, out=self.manifold_k.origin(q.shape, device=q.device))

        denorm = self.manifold_k.inner(None, out, keepdim=True)
        denorm = denorm.abs().clamp_min(1e-8).sqrt()
        out = 1. / self.manifold_k.k.sqrt() * out / denorm
        out = self.proj(out)
        return out
    
class EuclideanAttention(nn.Module):
    def __init__(self, manifold_E, in_dim, hidden_dim, out_dim, dropout):
        super(EuclideanAttention, self).__init__()
        # Define linear transformation in Euclidean space
        self.q_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        self.k_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        self.v_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        # self.weight = nn.Linear(hidden_dim, out_dim, bias=False) 
        self.manifold_E = manifold_E
        # Calculate the mapping of attention scores
        self.scalar_map = nn.Sequential(
            nn.Linear(2 * hidden_dim, 1, bias=False),
            nn.LeakyReLU()
        )
        
        # Output linear transformation
        self.proj = nn.Linear(hidden_dim, out_dim, bias=False)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_q, x_k, x_v, edge_index, agg_index=None):
        # Linear transformation to get q, k, v
        q = self.q_lin(x_q)
        k = self.k_lin(x_k)
        v = self.v_lin(x_v)
        
        # Get source node and target node
        src, dst = edge_index[0], edge_index[1]
        
        # If agg_index is not given, it defaults to the source node index
        agg_index = agg_index if agg_index is not None else src

        # Calculate the concatenation of q and k to calculate attention scores
        qk = torch.cat([q[src], k[dst]], dim=-1)
        
        # Calculate attention scores and perform softmax normalization
        score = self.scalar_map(qk).squeeze(-1)
        score = scatter_softmax(score, src, dim=-1)
        
        # Calculate attention aggregation results
        score_expanded = score.unsqueeze(1)  # [N] -> [N, 1]
        v_expanded = v[dst]  # [M, D] (D is feature dimension)
        out = scatter_sum(score_expanded * v_expanded, agg_index, dim=0, out=self.manifold_E.origin(q.shape, device=q.device))
        # out = scatter_sum(score_expanded * v_expanded, agg_index, dim=0)
        
        # Apply output linear transformation
        out = self.proj(out)
        # Normalization
        out = out / (out.norm(dim=-1, keepdim=True)+1e-8)
        
        return out

 
