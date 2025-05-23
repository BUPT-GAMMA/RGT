import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from modules.layers import EuclideanEncoder, ManifoldEncoder
from modules.basics import HyperbolicStructureLearner, SphericalStructureLearner, EuclideanStructureLearner
from manifolds import Lorentz, Sphere, ProductSpace, Euclidean
from modules.vq_E import VectorQuantize_E
from modules.vq_R import VectorQuantize_R

class RGT(nn.Module):
    def __init__(self,configs, n_layers, in_dim, hidden_dim, embed_dim, bias, activation, dropout):
        super(RGT, self).__init__()
        self.manifold_H = Lorentz()# Lorentz model, hyperbolic
        self.manifold_S = Sphere()# Spherical model
        self.manifold_E = Euclidean()# Euclidean model
        self.product = ProductSpace(*[(self.manifold_H, embed_dim),
                                      (self.manifold_S, embed_dim)])# *Unpack parameters, extract elements from the list one by one.
        self.init_block = InitBlock(self.manifold_H, self.manifold_S,
                                    in_dim, hidden_dim, embed_dim, bias,
                                    activation, dropout)
        self.blocks = nn.ModuleList([])
        for i in range(n_layers):
            self.blocks.append(StructuralBlock(self.manifold_H, self.manifold_S,self.manifold_E,
                                               embed_dim, hidden_dim, embed_dim, dropout))
        self.proj = nn.Sequential(nn.Linear(2 * embed_dim, hidden_dim),
                                  nn.ReLU(),
                                  nn.Linear(hidden_dim, embed_dim))
        
        
        self.vqblock = VQBlock(configs,self.manifold_H, self.manifold_S, self.manifold_E)  #后边用两个非欧空间
    def forward(self, data):
        x = data.x.clone()# Clone the original features without changing the original features data.x
        x_E, x_H, x_S = self.init_block(data.edge_index, data.tokens(data.n_id))  # [N, Hidden], get the coordinates of the three spaces
        # It only makes sense to perform sequence structure aggregation in Euclidean space later
        for i, block in enumerate(self.blocks):
            x_E, x_H, x_S = block((x_E, x_H, x_S), data)

        q_E, q_H, q_S, indices_E, indices_H, indices_S, commit_loss_E, commit_loss_H, commit_loss_S = self.vqblock(x_E, x_H, x_S)

        return x_E, x_H, x_S, q_E, q_H, q_S, commit_loss_E, commit_loss_H, commit_loss_S

    def loss(self, x_tuple):#对比损失函数
        """

        :param x_tuple: (x_E, x_H, x_S)
        :return:
        """

        x_E, x_H, x_S, q_E, q_H, q_S, commit_loss_E, commit_loss_H, commit_loss_S = x_tuple
        loss_E = commit_loss_E + commit_loss_H + commit_loss_S

        # 用量化后的编码平行传输计算损失
        H_E = self.manifold_H.proju(q_H, q_E)# Project x_E onto the tangent space of x_H
        S_E = self.manifold_S.proju(q_S, q_E)# Project x_E onto the tangent space of x_S

        H_E = self.manifold_H.transp0back(q_H, H_E)# H_E is parallel transported from point x_H to the tangent space of the pole
        S_E = self.manifold_S.transp0back(q_S, S_E)# H_E is parallel transported from point x_H to the tangent space of the pole
        # E = torch.cat([H_E, S_E], dim=-1)
        E = torch.mean(torch.stack([H_E, S_E], dim=0), dim=0)

        log0_H = self.manifold_H.logmap0(q_H)# Hyperbolic coordinates are also mapped to the tangent space of the pole
        log0_S = self.manifold_S.logmap0(q_S)# Spherical coordinates are also mapped to the tangent space of the pole
        H_E = self.proj(torch.cat([log0_H, H_E], dim=-1))# Concatenate H_E and log0_H and map to the hidden Euclidean space
        S_E = self.proj(torch.cat([log0_S, S_E], dim=-1))# Concatenate S_E and log0_S and map to the hidden Euclidean space
        loss_HS = self.cal_cl_loss(H_E, S_E)# Calculate contrast loss
        loss_HE = self.cal_cl_loss(H_E, E)
        loss_SE = self.cal_cl_loss(S_E, E)
        E = torch.cat([E, H_E, S_E], dim=-1)
        
        
        loss = loss_E+0.1*loss_HS+0.1*loss_HE+0.1*loss_SE   

        

        return loss, E

    def cal_cl_loss(self, x1, x2):
        EPS = 1e-6
        norm1 = x1.norm(dim=-1)
        norm2 = x2.norm(dim=-1)
        sim_matrix = torch.einsum('ik,jk->ij', x1, x2) / (torch.einsum('i,j->ij', norm1, norm2) + EPS)
        sim_matrix = torch.exp(sim_matrix / 0.2)
        pos_sim = sim_matrix.diag()
        loss_1 = pos_sim / (sim_matrix.sum(dim=-2) + EPS)
        loss_2 = pos_sim / (sim_matrix.sum(dim=-1) + EPS)

        loss_1 = -torch.log(loss_1).mean()
        loss_2 = -torch.log(loss_2).mean()
        loss = (loss_1 + loss_2) / 2.
        return loss


class InitBlock(nn.Module):
    def __init__(self, manifold_H, manifold_S, in_dim, hidden_dim, out_dim, bias, activation, dropout):
        super(InitBlock, self).__init__()
        self.Euc_init = EuclideanEncoder(in_dim, hidden_dim, out_dim, bias, activation, dropout)
        self.Hyp_init = ManifoldEncoder(manifold_H, in_dim, hidden_dim, out_dim, bias, None, 0.)
        self.Sph_init = ManifoldEncoder(manifold_S, in_dim, hidden_dim, out_dim, bias, None, 0.)



    def forward(self, edge_index, tokens):
        """

        :param tokens: input tokens
        :param x: raw features
        :param edge_index: edges
        :return: (E, H, S) Manifold initial representations
        """
        
        E = self.Euc_init(tokens)
        H = self.Hyp_init(tokens, edge_index)
        S = self.Sph_init(tokens, edge_index)
        return E, H, S
class VQBlock(nn.Module):
    def __init__(self, configs, manifold_H, manifold_S, manifold_E):
        super(VQBlock, self).__init__()
        
        self.Euc_vq = VectorQuantize_E(
        manifold=manifold_E,
        dim=configs.hidden_dim_vq,
        codebook_size=configs.codebook_size,
        codebook_dim=configs.code_dim,
        heads=configs.codebook_head,
        separate_codebook_per_head=True,
        decay=configs.codebook_decay,
        commitment_weight=configs.commit_weight,
        use_cosine_sim=True,  # Cosine Codebook Works, Euclidean Codebook Collapses，#选择的是Cosine码表，没算距离，说明不用更改。
        orthogonal_reg_weight=configs.ortho_reg_weight,
        orthogonal_reg_max_codes=configs.ortho_reg_max_codes,
        orthogonal_reg_active_codes_only=False,
        kmeans_init=False,
        ema_update=False,
    )
        self.Hyp_vq = VectorQuantize_R(
        manifold=manifold_H,
        dim=configs.hidden_dim_vq,
        codebook_size=configs.codebook_size,
        codebook_dim=configs.code_dim,
        heads=configs.codebook_head,
        separate_codebook_per_head=True,
        decay=configs.codebook_decay,
        commitment_weight=configs.commit_weight,
        use_cosine_sim=True,  # Cosine Codebook Works, Euclidean Codebook Collapses，#选择的是Cosine码表，没算距离，说明不用更改。
        orthogonal_reg_weight=configs.ortho_reg_weight,
        orthogonal_reg_max_codes=configs.ortho_reg_max_codes,
        orthogonal_reg_active_codes_only=False,
        kmeans_init=False,
        ema_update=False,
        learnable_codebook=True,
    )
        self.Sph_vq = VectorQuantize_R(   
        manifold=manifold_S,
        dim=configs.hidden_dim_vq,
        codebook_size=configs.codebook_size,
        codebook_dim=configs.code_dim,
        heads=configs.codebook_head,
        separate_codebook_per_head=True,
        decay=configs.codebook_decay,
        commitment_weight=configs.commit_weight,
        use_cosine_sim=True,  # Cosine Codebook Works, Euclidean Codebook Collapses，#选择的是Cosine码表，没算距离，说明不用更改。
        orthogonal_reg_weight=configs.ortho_reg_weight,
        orthogonal_reg_max_codes=configs.ortho_reg_max_codes,
        orthogonal_reg_active_codes_only=False,
        kmeans_init=False,
        ema_update=False,
        learnable_codebook=True,
    )
    def forward(self, x_E, x_H, x_S):
        """

        :param x: input 
        :param x: raw features
        :param edge_index: edges
        :return: (E, H, S) Manifold initial representations
        """
        
        quantize_E, indices_E, commit_loss_E, _  = self.Euc_vq(x_E)#测试实验时，类似于不同空间的测试，用不同的vq对应不同的几何词汇，探究树适合双曲vq，环适合球面vq，序列适合欧式vq
        quantize_H, indices_H, commit_loss_H, _  = self.Hyp_vq(x_H)
        quantize_S, indices_S, commit_loss_S, _  = self.Sph_vq(x_S)

        return quantize_E, quantize_H, quantize_S, indices_E, indices_H, indices_S, commit_loss_E, commit_loss_H, commit_loss_S
#初始化类对象时候是在初始化init中的参数，训练时候，模型需要传入前向传播的参数得到模型输出，输出进入损失函数，然后进行反向传播
class StructuralBlock(nn.Module):
    def __init__(self, manifold_H, manifold_S, manifold_E, in_dim, hidden_dim, out_dim, dropout):
        super(StructuralBlock, self).__init__()
        self.manifold_H = manifold_H
        self.manifold_S = manifold_S
        self.manifold_E = manifold_E
        self.Hyp_learner = HyperbolicStructureLearner(self.manifold_H, self.manifold_S, in_dim, hidden_dim, out_dim, dropout)
        self.Sph_learner = SphericalStructureLearner(self.manifold_H, self.manifold_S, in_dim, hidden_dim, out_dim, dropout)
        self.Euc_learner = EuclideanStructureLearner(self.manifold_E, in_dim, hidden_dim, out_dim, dropout)

        self.proj = self.proj = nn.Sequential(nn.Linear(3 * out_dim, hidden_dim),
                                  nn.ReLU(),
                                  nn.Linear(hidden_dim, out_dim))

    def forward(self, x_tuple, data):

        x_E, x_H, x_S = x_tuple
        x_H = self.Hyp_learner(x_H, x_S, data.batch_tree )# Get the hyperbolic coordinates of the node
        x_S = self.Sph_learner(x_H, x_S, data.batch_cycle)# Get the spherical coordinates of the node
        x_E = self.Euc_learner(x_E, data.batch_sequence)# Get the Euclidean coordinates of the node, the tangent space of the spherical pole
        
        H_E = self.manifold_H.proju(x_H, x_E)# Project x_E onto the tangent space of x_H
        S_E = self.manifold_S.proju(x_S, x_E)# Project x_E onto the tangent space of x_S

        H_E = self.manifold_H.transp0back(x_H, H_E) # H_E is parallel transported from point x_H to the tangent space of the pole to get the hyperbolic encoding
        S_E = self.manifold_S.transp0back(x_S, S_E) # S_E is parallel transported from point x_S to the tangent space of the pole to get the spherical encoding

        E = torch.cat([x_E, H_E, S_E], dim=-1)
        x_E = self.proj(E)# Get the final Euclidean encoding for projection
        x_E = x_E / (x_E.norm(dim=-1, keepdim=True) + 1e-8)
        return x_E, x_H, x_S