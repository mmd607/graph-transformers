import numpy as np
import pytest
import torch

from gtlab.data import CSL_SKIPS, csl, lap_pe, rwse, spd, tree
from gtlab.models import Net
from gtlab.train import train


def test_tree_label_is_the_matching_leaf():
    g = tree(20, 3, seed=1)
    K, N = 8, 15
    for i in range(20):
        X = g.X[i]
        target = int(X[0, :K].argmax())
        leaf = [j for j in range(N - K, N) if X[j, target] == 1][0]
        assert int(X[leaf, K:2 * K].argmax()) == int(g.y[i])


def test_spd_labels_match_floyd_warshall():
    g = spd(30, seed=2)
    for i in range(30):
        n = int(g.mask[i].sum())
        A = g.A[i, :n, :n].numpy()
        D = np.where(A > 0, 1.0, np.inf); np.fill_diagonal(D, 0)
        for k in range(n):
            D = np.minimum(D, D[:, [k]] + D[[k], :])
        s, t = int(g.q[i]), int(np.nonzero(g.X[i, :n, 2].numpy())[0][0])
        assert min(int(D[s, t]), 10) - 1 == int(g.y[i])


def _wl_histogram(A, rounds=5):
    n = len(A)
    col = [0] * n
    for _ in range(rounds):
        sig = [(col[v], tuple(sorted(col[u] for u in np.nonzero(A[v])[0]))) for v in range(n)]
        lut = {s: i for i, s in enumerate(sorted(set(sig)))}
        col = [lut[s] for s in sig]
    return sorted(col)


def test_csl_classes_are_1wl_equivalent_but_rwse_separates_them():
    g = csl(1)
    hists = {tuple(_wl_histogram(g.A[i].numpy())) for i in range(len(g))}
    assert len(hists) == 1                              # 1-WL sees all 10 classes as the same graph
    assert (g.A.sum(-1)[g.mask] == 4).all()
    R = rwse(g.A, g.mask, 16)[:, 0]                     # every node of a CSL graph has the same encoding
    assert len({tuple(np.round(r.numpy(), 6)) for r in R}) == len(CSL_SKIPS)


@pytest.mark.parametrize("kind,pe", [("gcn", "none"), ("gin", "none"), ("gat", "none"), ("gin_vn", "none"),
                                     ("gt", "rwse"), ("gps", "rwse")])
def test_models_are_permutation_invariant(kind, pe):
    torch.manual_seed(0)
    g = spd(4, seed=3)
    g.q[:] = -1                                         # graph-level readout
    m = Net(kind, 3, 10, d=32, layers=2, pe=pe).eval()
    p = rwse(g.A, g.mask) if pe == "rwse" else None
    out = m(g.X, g.A, g.mask, g.q, p)
    n = int(g.mask[0].sum())
    perm = torch.cat([torch.randperm(n), torch.arange(n, g.A.shape[1])])
    A2, X2, M2 = g.A[:, perm][:, :, perm], g.X[:, perm], g.mask[:, perm]
    p2 = rwse(A2, M2) if pe == "rwse" else None
    out2 = m(X2, A2, M2, g.q, p2)
    assert torch.allclose(out[0], out2[0], atol=1e-5)


def test_gin_cannot_separate_csl_but_rwse_transformer_can():
    torch.manual_seed(0)
    g = csl(1)
    gin = Net("gin", 1, 10, d=32, layers=3).eval()
    out = gin(g.X, g.A, g.mask, g.q)
    assert torch.allclose(out, out[:1].expand_as(out), atol=1e-5)
    gt = Net("gt", 1, 10, d=32, layers=2, pe="rwse").eval()
    out = gt(g.X, g.A, g.mask, g.q, rwse(g.A, g.mask))
    assert (out - out[:1]).abs().amax() > 1e-3


def test_lap_pe_is_orthonormal():
    g = spd(3, seed=4)
    P = lap_pe(g.A, g.mask, 4)
    n = int(g.mask[0].sum())
    V = P[0, :n]
    assert torch.allclose(V.T @ V, torch.eye(4), atol=1e-4)


def test_training_beats_chance():
    tr, te = tree(1500, 2, seed=0), tree(300, 2, seed=1)
    _, info = train("gt", tr, te, steps=300, batch=64, lr=2e-3, d=32, layers=2)
    assert info["test_acc"] > 0.5                       # chance is 0.25
