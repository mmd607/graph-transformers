"""Training loop. Laplacian eigenvectors are only defined up to sign, so their signs are flipped at random
during training (Dwivedi et al. 2020); RWSE needs no such augmentation."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .data import Graphs, lap_pe, rwse
from .models import Net


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encodings(g: Graphs, pe: str, dim=16):
    if pe == "lap":
        return lap_pe(g.A.cpu(), g.mask.cpu(), dim).to(g.A.device)
    if pe == "rwse":
        return rwse(g.A, g.mask, dim)
    return None


@torch.no_grad()
def accuracy(model, g: Graphs, pe_t, batch=256):
    model.eval()
    ok = 0
    for i in range(0, len(g), batch):
        s = slice(i, i + batch)
        out = model(g.X[s], g.A[s], g.mask[s], g.q[s], None if pe_t is None else pe_t[s])
        ok += int((out.argmax(-1) == g.y[s]).sum())
    model.train()
    return ok / len(g)


def train(kind, tr: Graphs, te: Graphs, pe="none", layers=4, d=96, steps=3000, batch=64, lr=1e-3, seed=0, log=None, label=""):
    dev = tr.A.device
    torch.manual_seed(seed)
    pe_tr, pe_te = encodings(tr, pe), encodings(te, pe)
    model = Net(kind, tr.X.shape[-1], tr.n_classes, d=d, layers=layers, pe=pe).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator(device=dev).manual_seed(seed)
    t0, warm = time.time(), max(1, steps // 20)
    for s in range(steps):
        f = s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        for gr in opt.param_groups:
            gr["lr"] = lr * max(f, 0.02)
        i = torch.randint(0, len(tr), (batch,), device=dev, generator=g)
        p = None
        if pe_tr is not None:
            p = pe_tr[i]
            if pe == "lap":
                p = p * (torch.randint(0, 2, (batch, 1, p.shape[-1]), device=dev, generator=g) * 2 - 1)
        out = model(tr.X[i], tr.A[i], tr.mask[i], tr.q[i], p)
        loss = F.cross_entropy(out, tr.y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and (s + 1) % max(1, steps // 4) == 0:
            log(f"    {label} step {s + 1}/{steps}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")
    return model, dict(train_acc=accuracy(model, tr.index(slice(0, 2000)), None if pe_tr is None else pe_tr[:2000]),
                       test_acc=accuracy(model, te, pe_te), train_seconds=time.time() - t0,
                       params=sum(p.numel() for p in model.parameters()))
