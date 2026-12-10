"""The benchmark behind the README.

    oversquash   NeighborsMatch trees of depth 2-6: train and test accuracy per model
    spd          shortest-path distance: accuracy overall and by true distance
    csl          the 1-WL-indistinguishable CSL graphs: which models can separate them at all
"""
from __future__ import annotations

import time

import torch

from .data import csl, spd, tree
from .train import device_default, encodings, train

STAGES = ["oversquash", "spd", "csl"]


def run(quick=False, device=None, log=print, only=None):
    dev = device or device_default()
    stages = only or STAGES
    S = 100 if quick else 4000
    n_tr, n_te = (600, 200) if quick else (10000, 1000)
    res = dict(config=dict(device=str(dev), steps=S, n_train=n_tr, n_test=n_te), seconds={})

    def fit(kind, tr, te, pe="none", layers=4, label=""):
        _, info = train(kind, tr, te, pe=pe, layers=layers, steps=S, log=None, label=label)
        log(f"  {label:34s} train {info['train_acc']:.3f}  test {info['test_acc']:.3f}  ({info['train_seconds']:.0f}s)")
        return info

    if "oversquash" in stages:
        t0 = time.time(); log("== oversquash (NeighborsMatch)")
        rows = []
        for depth in ((2, 3) if quick else (2, 3, 4, 5, 6)):
            tr, te = tree(n_tr, depth, seed=0).to(dev), tree(n_te, depth, seed=1).to(dev)
            for name, kind, pe, L in (("GCN", "gcn", "none", depth + 1), ("GIN", "gin", "none", depth + 1),
                                      ("GAT", "gat", "none", depth + 1), ("GIN + virtual node", "gin_vn", "none", depth + 1),
                                      ("Transformer, no PE", "gt", "none", 4), ("GPS (GIN + attention), RWSE", "gps", "rwse", depth + 1)):
                info = fit(kind, tr, te, pe, L, label=f"depth {depth} {name}")
                rows.append(dict(model=name, depth=depth, layers=L, **info))
        res["oversquash"] = rows
        res["seconds"]["oversquash"] = time.time() - t0

    if "spd" in stages:
        t0 = time.time(); log("== spd (shortest-path distance)")
        tr, te = spd(n_tr, seed=0).to(dev), spd(n_te, seed=1).to(dev)
        rows = []
        for name, kind, pe, L in (("GCN", "gcn", "none", 6), ("GIN", "gin", "none", 6), ("GAT", "gat", "none", 6),
                                  ("GIN + virtual node", "gin_vn", "none", 6), ("Transformer, no PE", "gt", "none", 6),
                                  ("Transformer + LapPE", "gt", "lap", 6), ("Transformer + RWSE", "gt", "rwse", 6),
                                  ("GPS, RWSE", "gps", "rwse", 6)):
            model, info = train(kind, tr, te, pe=pe, layers=L, steps=S)
            pe_te = encodings(te, pe)
            with torch.no_grad():
                model.eval()
                pred = torch.cat([model(te.X[i:i + 256], te.A[i:i + 256], te.mask[i:i + 256], te.q[i:i + 256],
                                        None if pe_te is None else pe_te[i:i + 256]).argmax(-1) for i in range(0, len(te), 256)])
            by_d = {int(d) + 1: float((pred[te.y == d] == d).float().mean()) for d in te.y.unique()}
            counts = {int(d) + 1: int((te.y == d).sum()) for d in te.y.unique()}
            log(f"  {name:34s} train {info['train_acc']:.3f}  test {info['test_acc']:.3f}  ({info['train_seconds']:.0f}s)")
            rows.append(dict(model=name, layers=L, acc_by_distance=by_d, count_by_distance=counts, **info))
        res["spd"] = rows
        res["seconds"]["spd"] = time.time() - t0

    if "csl" in stages:
        t0 = time.time(); log("== csl")
        tr, te = csl(20 if quick else 150, seed=0).to(dev), csl(10 if quick else 50, seed=1).to(dev)
        rows = []
        for name, kind, pe in (("GCN", "gcn", "none"), ("GIN", "gin", "none"), ("GAT", "gat", "none"),
                               ("GIN + virtual node", "gin_vn", "none"), ("Transformer, no PE", "gt", "none"),
                               ("Transformer + LapPE", "gt", "lap"), ("Transformer + RWSE", "gt", "rwse"), ("GPS, RWSE", "gps", "rwse")):
            info = fit(kind, tr, te, pe, 4, label=name)
            rows.append(dict(model=name, **info))
        res["csl"] = rows
        res["seconds"]["csl"] = time.time() - t0
    res["total_seconds"] = sum(res["seconds"].values())
    return res
