"""Message-passing networks and graph transformers on dense, padded graph batches.

    GCN     Kipf & Welling 2017         H' = act(D^-1/2 (A + I) D^-1/2 H W)
    GIN     Xu et al. 2019              H' = MLP((1 + eps) H + A H)            (as expressive as 1-WL)
    GAT     Velickovic et al. 2018      attention restricted to neighbours (and self)
    GIN+VN  Gilmer et al. 2017          a virtual node connected to every node, updated every layer
    GT      Dwivedi & Bresson 2021      full self-attention over all nodes; structure enters only through
                                        positional encodings (none, LapPE, RWSE)
    GPS     Rampasek et al. 2022        each layer = local GIN message passing + global attention, summed
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(din, dh, dout):
    return nn.Sequential(nn.Linear(din, dh), nn.GELU(), nn.Linear(dh, dout))


class GCNLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h, A, mask):
        Ai = A + torch.eye(A.shape[-1], device=A.device) * mask[..., None]
        deg = Ai.sum(-1).clamp_min(1)
        An = Ai / torch.sqrt(deg[..., :, None] * deg[..., None, :])
        return An @ self.lin(h)


class GINLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = mlp(d, 2 * d, d)

    def forward(self, h, A, mask):
        return self.mlp((1 + self.eps) * h + A @ h)


class GATLayer(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)

    def forward(self, h, A, mask):
        G, N, _ = h.shape
        z = self.W(h).view(G, N, self.h, self.dh)
        e = (z * self.a_dst).sum(-1)[:, :, None] + (z * self.a_src).sum(-1)[:, None]    # (G, N_dst, N_src, H)
        adj = (A + torch.eye(N, device=A.device)) > 0
        e = F.leaky_relu(e, 0.2).masked_fill(~adj[..., None], float("-inf"))
        att = torch.softmax(e, 2).nan_to_num(0.0)
        return torch.einsum("gijh,gjhd->gihd", att, z).reshape(G, N, -1)


class Attention(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, h, mask):
        G, N, D = h.shape
        q, k, v = self.qkv(h).view(G, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return self.o(y.transpose(1, 2).reshape(G, N, D))


class Net(nn.Module):
    """kind: gcn | gin | gat | gin_vn | gt | gps;  pe: none | lap | rwse."""

    def __init__(self, kind, d_in, n_classes, d=96, layers=4, pe="none", pe_dim=16, heads=4):
        super().__init__()
        self.kind, self.pe = kind, pe
        self.inp = nn.Linear(d_in, d)
        if pe != "none":
            self.pe_lin = nn.Linear(pe_dim, d)
        self.norm1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        if kind in ("gt", "gps"):
            self.att = nn.ModuleList(Attention(d, heads) for _ in range(layers))
            self.ffn = nn.ModuleList(mlp(d, 2 * d, d) for _ in range(layers))
        if kind in ("gcn", "gin", "gat", "gin_vn", "gps"):
            L = {"gcn": GCNLayer, "gin": GINLayer, "gin_vn": GINLayer, "gps": GINLayer, "gat": lambda d: GATLayer(d, heads)}[kind]
            self.mp = nn.ModuleList(L(d) for _ in range(layers))
        if kind == "gin_vn":
            self.vn = nn.ModuleList(mlp(d, 2 * d, d) for _ in range(layers))
        self.head = mlp(d, d, n_classes)

    def forward(self, X, A, mask, q, pe=None):
        h = self.inp(X)
        if self.pe != "none":
            h = h + self.pe_lin(pe)
        m = mask.float()[..., None]
        h = h * m
        vn = torch.zeros(h.shape[0], 1, h.shape[-1], device=h.device)
        for i in range(len(self.norm1)):
            if self.kind == "gt":
                h = h + self.att[i](self.norm1[i](h), mask)
                h = h + self.ffn[i](self.norm2[i](h))
            elif self.kind == "gps":
                x = self.norm1[i](h)
                h = h + self.mp[i](x, A, mask) + self.att[i](x, mask)
                h = h + self.ffn[i](self.norm2[i](h))
            else:
                if self.kind == "gin_vn":
                    h = h + vn
                h = h + F.gelu(self.mp[i](self.norm1[i](h), A, mask))
                if self.kind == "gin_vn":
                    vn = vn + self.vn[i](((h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)))
            h = h * m
        pooled = (h * m).sum(1) / m.sum(1)
        node = h[torch.arange(len(h), device=h.device), q.clamp_min(0)]
        r = torch.where((q >= 0)[:, None], node, pooled)
        return self.head(r)
