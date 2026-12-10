"""gtlab: graph transformers vs message passing, on tasks that isolate over-squashing, long range and expressivity.

    python -m gtlab benchmark [--quick] [--out docs] [--only oversquash spd csl]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

COL = {"GCN": "#9ca3af", "GIN": "#2563eb", "GAT": "#0891b2", "GIN + virtual node": "#16a34a",
       "Transformer, no PE": "#f59e0b", "Transformer + LapPE": "#ea580c", "Transformer + RWSE": "#dc2626",
       "GPS (GIN + attention), RWSE": "#7c3aed", "GPS, RWSE": "#7c3aed"}


def plot(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ov = res["oversquash"]
    names = list(dict.fromkeys(r["model"] for r in ov))
    for ax, key, title in ((axes[0, 0], "test_acc", "(a) NeighborsMatch: test accuracy"),
                           (axes[0, 1], "train_acc", "(b) NeighborsMatch: training accuracy (fitting, not generalising)")):
        for n in names:
            rr = sorted([r for r in ov if r["model"] == n], key=lambda r: r["depth"])
            ax.plot([r["depth"] for r in rr], [r[key] for r in rr], "o-", color=COL[n], label=n)
        d = sorted({r["depth"] for r in ov})
        ax.plot(d, [1 / 2 ** x for x in d], "k:", lw=1, label="chance (1 / 2^depth)")
        ax.set(xlabel="tree depth r (2^r leaves must reach the root)", ylabel="accuracy", ylim=(0, 1.05), title=title)
        ax.set_xticks(d)
        ax.legend(fontsize=7)

    sp = res["spd"]
    ax = axes[0, 2]
    ax.barh(range(len(sp))[::-1], [r["test_acc"] for r in sp], color=[COL[r["model"]] for r in sp])
    for i, r in zip(range(len(sp))[::-1], sp):
        ax.text(r["test_acc"] + 0.01, i, f"{r['test_acc']:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(sp))[::-1], [r["model"] for r in sp], fontsize=8)
    ax.set(xlim=(0, 1.1), xlabel="test accuracy (10 classes)", title="(c) Shortest-path distance between two marked nodes")

    ax = axes[1, 0]
    for r in sp:
        ds = sorted(int(k) for k in r["acc_by_distance"])
        ax.plot(ds, [r["acc_by_distance"][str(k)] if str(k) in r["acc_by_distance"] else r["acc_by_distance"][k] for k in ds],
                "o-", ms=3, color=COL[r["model"]], label=r["model"])
    ax.axvline(6.5, color="black", ls=":", lw=1)
    ax.text(6.6, 0.95, "beyond 6 hops\n(the MPNNs' receptive field)", fontsize=7, va="top")
    ax.set(xlabel="true distance (10 = 10 or more)", ylabel="accuracy", ylim=(0, 1.05), title="(d) Shortest-path accuracy by distance")
    ax.legend(fontsize=6)

    cs = res["csl"]
    ax = axes[1, 1]
    ax.bar(range(len(cs)), [r["test_acc"] for r in cs], color=[COL[r["model"]] for r in cs])
    ax.axhline(0.1, color="black", ls=":", lw=1, label="chance")
    for i, r in enumerate(cs):
        ax.text(i, r["test_acc"] + 0.01, f"{r['test_acc']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(cs)), [r["model"] for r in cs], rotation=30, ha="right", fontsize=8)
    ax.set(ylim=(0, 1.1), ylabel="test accuracy", title="(e) CSL graphs: invisible to 1-WL")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.scatter([r["params"] for r in sp], [r["train_seconds"] for r in sp], c=[COL[r["model"]] for r in sp], s=60)
    for r in sp:
        ax.annotate(r["model"], (r["params"], r["train_seconds"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set(xlabel="parameters", ylabel="training time (s), shortest-path task", title="(f) Cost")

    fig.suptitle("Message passing vs graph transformers on tasks with exact answers", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="gtlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    a = p.parse_args(argv)
    res = run(quick=a.quick, only=a.only)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        for k in a.only:
            old[k] = res[k]
            old.setdefault("seconds", {})[k] = res["seconds"][k]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    res = json.loads(json.dumps(res))
    if all(s in res for s in STAGES):
        plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
