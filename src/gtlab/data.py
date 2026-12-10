"""Synthetic graph tasks with exact labels, each isolating one failure mode of message passing.

    tree   NeighborsMatch (Alon & Yahav 2021): a binary tree of depth r; every leaf has a key and a label, the
           root holds a query key and must output the label of the leaf with that key. All 2^r leaves must be
           squeezed through the root's fixed-size vector: over-squashing grows with r.
    spd    shortest-path distance between two marked nodes of a sparse random graph (long-range reasoning;
           a k-layer MPNN cannot see further than k hops)
    csl    circular skip-link graphs CSL(41, s) (Murphy et al. 2019): 10 classes of 4-regular graphs that
           1-WL, and therefore every standard MPNN, cannot tell apart

Graphs are dense and padded: A (G, N, N), X (G, N, F), mask (G, N), y (G,), q (G,) = readout node (-1 = mean pool).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch


class Graphs:
    def __init__(self, A, X, mask, y, q, n_classes):
        self.A, self.X, self.mask, self.y, self.q, self.n_classes = A, X, mask, y, q, n_classes

    def __len__(self):
        return len(self.y)

    def to(self, dev):
        return Graphs(*(t.to(dev) for t in (self.A, self.X, self.mask, self.y, self.q)), self.n_classes)

    def index(self, i):
        return Graphs(self.A[i], self.X[i], self.mask[i], self.y[i], self.q[i], self.n_classes)


def _pack(adjs, feats, ys, qs, n_classes):
    N = max(len(a) for a in adjs)
    G, F = len(adjs), feats[0].shape[1]
    A = torch.zeros(G, N, N); X = torch.zeros(G, N, F); M = torch.zeros(G, N, dtype=torch.bool)
    for i, (a, f) in enumerate(zip(adjs, feats)):
        n = len(a)
        A[i, :n, :n] = torch.as_tensor(a, dtype=torch.float32)
        X[i, :n] = torch.as_tensor(f, dtype=torch.float32)
        M[i, :n] = True
    return Graphs(A, X, M, torch.as_tensor(ys), torch.as_tensor(qs), n_classes)


def tree(n, depth, seed=0):
    rng = np.random.default_rng(seed)
    N, K = 2 ** (depth + 1) - 1, 2 ** depth
    a = np.zeros((N, N), np.float32)
    for i in range(1, N):
        p = (i - 1) // 2
        a[i, p] = a[p, i] = 1
    leaves = np.arange(N - K, N)
    adjs, feats, ys, qs = [], [], [], []
    for _ in range(n):
        f = np.zeros((N, 2 * K + 2), np.float32)
        keys, labels = rng.permutation(K), rng.permutation(K)
        f[leaves, keys] = 1
        f[leaves, K + labels] = 1
        f[leaves, 2 * K] = 1                      # "leaf" flag
        target = int(rng.integers(K))
        f[0, target] = 1
        f[0, 2 * K + 1] = 1                       # "root" flag
        adjs.append(a); feats.append(f); ys.append(int(labels[keys == target][0])); qs.append(0)
    return _pack(adjs, feats, ys, qs, K)


def _bfs(adj, s):
    d = np.full(len(adj), -1)
    d[s] = 0
    dq = deque([s])
    while dq:
        u = dq.popleft()
        for v in np.nonzero(adj[u])[0]:
            if d[v] < 0:
                d[v] = d[u] + 1
                dq.append(v)
    return d


def spd(n, n_nodes=(20, 32), max_d=10, seed=0):
    """Random tree plus a few extra edges (connected, sparse, long paths). Label: distance between the two
    marked nodes, 1..max_d (larger distances are clipped into the last class)."""
    rng = np.random.default_rng(seed)
    adjs, feats, ys, qs = [], [], [], []
    while len(ys) < n:
        m = int(rng.integers(n_nodes[0], n_nodes[1] + 1))
        a = np.zeros((m, m), np.float32)
        order = rng.permutation(m)
        for i in range(1, m):                     # random recursive tree: path-like enough for long distances
            j = order[int(rng.integers(max(0, i - 3), i))]
            a[order[i], j] = a[j, order[i]] = 1
        for _ in range(int(0.1 * m)):
            u, v = rng.integers(0, m, 2)
            if u != v:
                a[u, v] = a[v, u] = 1
        s, t = rng.choice(m, 2, replace=False)
        d = int(_bfs(a, s)[t])
        f = np.zeros((m, 3), np.float32)
        f[:, 0] = 1; f[s, 1] = 1; f[t, 2] = 1
        adjs.append(a); feats.append(f); ys.append(min(d, max_d) - 1); qs.append(int(s))
    return _pack(adjs, feats, ys, qs, max_d)


CSL_SKIPS = [2, 3, 4, 5, 6, 9, 11, 12, 13, 16]


def csl(n_per_class, n_nodes=41, seed=0):
    rng = np.random.default_rng(seed)
    adjs, feats, ys, qs = [], [], [], []
    for c, s in enumerate(CSL_SKIPS):
        base = np.zeros((n_nodes, n_nodes), np.float32)
        for i in range(n_nodes):
            for j in (i + 1, i + s):
                base[i, j % n_nodes] = base[j % n_nodes, i] = 1
        for _ in range(n_per_class):
            p = rng.permutation(n_nodes)                     # same graph, nodes relabelled
            adjs.append(base[np.ix_(p, p)]); feats.append(np.ones((n_nodes, 1), np.float32)); ys.append(c); qs.append(-1)
    idx = rng.permutation(len(ys))
    return _pack([adjs[i] for i in idx], [feats[i] for i in idx], [ys[i] for i in idx], [qs[i] for i in idx], len(CSL_SKIPS))


# ---------------------------------------------------------------- positional / structural encodings
def lap_pe(A, mask, k=8):
    """Eigenvectors of the symmetric normalised Laplacian for the k smallest non-trivial eigenvalues
    (zero-padded when a graph has fewer nodes). Defined only up to sign (and basis, for repeated eigenvalues)."""
    G, N, _ = A.shape
    out = torch.zeros(G, N, k)
    for g in range(G):
        n = int(mask[g].sum())
        a = A[g, :n, :n].double()
        deg = a.sum(1).clamp_min(1)
        L = torch.eye(n, dtype=torch.float64) - a / torch.sqrt(deg[:, None] * deg[None])
        _, vec = torch.linalg.eigh(L)
        v = vec[:, 1:k + 1].float()
        out[g, :n, :v.shape[1]] = v
    return out


def rwse(A, mask, k=16, chunk=512):
    """Random-walk structural encoding: return probabilities [(D^-1 A)^t]_ii for t = 1..k (Dwivedi et al. 2022).
    Invariant to node relabelling and needs no sign convention. Computed in chunks of graphs to bound memory."""
    outs = []
    for i in range(0, A.shape[0], chunk):
        a = A[i:i + chunk]
        P = a / a.sum(-1, keepdim=True).clamp_min(1)
        out, Pt = [], P
        for _ in range(k):
            out.append(torch.diagonal(Pt, dim1=-2, dim2=-1))
            Pt = Pt @ P
        outs.append(torch.stack(out, -1))
    return torch.cat(outs) * mask[..., None]
