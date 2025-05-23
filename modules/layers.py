import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_scatter import scatter_sum
import math
from manifolds import Lorentz, Sphere
from torch_geometric.nn.conv import GCNConv


class EuclideanEncoder(nn.Module):
    """
    This module can be implemented by any unstructured model, e.g. MLPs, Transformers, LLMs.
    Here we use MLP as a basic example and fine-tune it.
    But for other models like Transformer and LLM, we can pretrain it.
    """
    def __init__(self, in_dim, hidden_dim, out_dim, bias=True, activation=F.relu, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(in_dim, hidden_dim, bias=bias)
        self.activation = F.relu
        self.proj = nn.Linear(hidden_dim, out_dim, bias=bias)
        self.drop = dropout

    def forward(self, x):
        x = self.activation(self.lin(x))
        x = self.proj(F.dropout(x, p=self.drop, training=self.training))#部分神经元被dropout，防止过拟合
        x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        return x


class ManifoldEncoder(nn.Module):
    def __init__(self, manifold, in_dim, hidden_dim, out_dim, bias=True, activation=None, dropout=0.1):
        super().__init__()
        self.manifold = manifold
        self.lin = ConstCurveLinear(manifold, in_dim, out_dim, bias=bias, dropout=dropout, activation=activation)
        self.agg = ConstCurveAgg(manifold, out_dim, dropout, use_att=False)#注意力聚合

    def forward(self, x, edge_index):
        x = self.manifold.expmap0(x)#将x谱特征映射到流形上，作为坐标，expmap0(x) 会将 x 从切空间 映射到流形上原点附近的点，并确保映射结果满足流形的几何结构
        x = self.lin(x)#将x坐标进行线性变换，得到流形保持的新的坐标
        x = self.agg(x, edge_index)#将x坐标进行聚合，得到新的坐标
        return x


class ConstCurveLinear(nn.Module):
    def __init__(self,
                 manifold,
                 in_features,
                 out_features,
                 bias=True,
                 dropout=0.0,
                 scale=10,
                 fixscale=False,
                 activation=None):
        super().__init__()
        self.manifold = manifold
        self.activation = activation
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = nn.Linear(
            self.in_features, self.out_features, bias=bias)
        self.reset_parameters()
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(()) * math.log(scale), requires_grad=not fixscale)
        self.sign = -1. if isinstance(manifold, Lorentz) else 1.

    def forward(self, x):#对应文中公式3,流形保持的线性运算
        if self.activation is not None:
            x = self.activation(x)
        x = self.weight(self.dropout(x))
        x_narrow = x.narrow(-1, 1, x.shape[-1] - 1)#对应公式中x去除了xt，得到xs，-1表示最后一个维度，通常是特征维度，1表示从第二个维度开始，x.shape[-1] - 1表示从第二个维度开始，取x.shape[-1] - 1个维度
        time = x.narrow(-1, 0, 1).sigmoid() * self.scale.exp() + 1.1 if isinstance(self.manifold, Lorentz)  \
        else x.narrow(-1, 0, 1).sigmoid() - 0.5
        scale = self.sign * (1. / self.manifold.k - time * time) / \
            (x_narrow * x_narrow).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        x = torch.cat([time, x_narrow * scale.sqrt()], dim=-1)
        return x

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.out_features)
        step = self.in_features
        nn.init.uniform_(self.weight.weight, -stdv, stdv)
        with torch.no_grad():
            for idx in range(0, self.in_features, step):
                self.weight.weight[:, idx] = 0
        if self.bias:
            nn.init.constant_(self.weight.bias, 0)


class ConstCurveAgg(nn.Module):
    """
    Lorentz aggregation layer.
    """

    def __init__(self, manifold, in_features, dropout=0.0, use_att=False):
        super(ConstCurveAgg, self).__init__()
        self.manifold = manifold

        self.in_features = in_features
        self.dropout = dropout
        self.use_att = use_att
        if self.use_att:
            self.key_linear = ConstCurveLinear(manifold, in_features, in_features)
            self.query_linear = ConstCurveLinear(manifold, in_features, in_features)
            self.bias = nn.Parameter(torch.zeros(()) + 20)
            self.scale = nn.Parameter(torch.zeros(()) + math.sqrt(in_features))
        self.neg_dist = lambda x, y: 2 + 2 * manifold.cinner(x, y) if isinstance(manifold, Lorentz) \
            else lambda x, y: -manifold.dist(x, y) ** 2
        self.sign = -1. if isinstance(manifold, Lorentz) else 1.

    def forward(self, x, edge_index):#对应文中公式4
        src, dst = edge_index[0], edge_index[1]
        if self.use_att:
            query = self.query_linear(x)
            key = self.key_linear(x)
            att_adj = 2 + 2 * self.manifold.cinner(query[dst], key[src])
            att_adj = att_adj / self.scale + self.bias
            att_adj = torch.sigmoid(att_adj)
            support_t = scatter_sum(att_adj * x[dst], src, dim=0)#将每个目标节点 dst 的加权特征根据其对应的源节点 src 聚合,scatter_sum 将相同的 src 索引下的加权特征进行求和，从而更新源节点的特征。
        else:
            support_t = scatter_sum(x[dst], src, dim=0)

        denorm = self.sign * self.manifold.inner(None, support_t, keepdim=True)
        denorm = denorm.abs().clamp_min(1e-8).sqrt()# clamp_min 防止除零错误
        output = 1. / self.manifold.k.sqrt() * support_t / denorm
        return output


# if __name__ == '__main__':
    # manifold = Lorentz()
    # manifold = Sphere()

    # x = manifold.random_normal((3, 4))#流形的随机初始化
    
    # edge_index = torch.tensor([[0, 1, 1, 2], [1, 2, 0, 1]], dtype=torch.long)
    # lin = ConstCurveLinear(manifold, 4, 4)
    # y = lin(x)
    # print(manifold.check_point_on_manifold(y))
    # agg = ConstCurveAgg(manifold, 4, 0.1, True)
    # z = agg(y, edge_index)
    # print(z.shape)
    # print(manifold.check_point_on_manifold(z))

    # x = torch.randn((3, 4))
    # encoder = ManifoldEncoder(manifold, 4, 4)
    # y = encoder(x)
    # print(manifold.check_point_on_manifold(y))