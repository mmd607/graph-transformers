# gtlab: message passing vs graph transformers on tasks with exact answers

Graph neural networks that pass messages along edges (GCN, GIN, GAT) have three well-known limits:

- **Over-squashing.** Information from an exponentially growing neighbourhood has to fit through one fixed-size vector.
- **Limited reach.** A k-layer network cannot see further than k hops.
- **Limited expressive power.** They cannot tell apart graphs that the 1-Weisfeiler-Leman test cannot tell apart.

Graph transformers (full attention over all nodes, plus positional or structural encodings) and hybrids such as GPS were proposed to fix these limits. This repository implements six models in PyTorch and tests each limit with a synthetic task whose correct answer is known exactly, so every failure can be traced to its cause.

**Models** (`src/gtlab/models.py`). All have hidden width 96 and run on dense, padded batches:

| Model | Layer |
|---|---|
| GCN (Kipf & Welling 2017) | H′ = D^−½ (A + I) D^−½ H W |
| GIN (Xu et al. 2019) | H′ = MLP((1 + ε) H + A H), as expressive as 1-WL |
| GAT (Veličković et al. 2018) | 4-head attention restricted to neighbours and self |
| GIN + virtual node (Gilmer et al. 2017) | GIN plus one extra node connected to every node, updated every layer |
| Graph transformer (Dwivedi & Bresson 2021) | full self-attention over all nodes; the graph enters only through an encoding: none, Laplacian eigenvectors (LapPE, with random sign flips in training), or random-walk return probabilities (RWSE) |
| GPS (Rampášek et al. 2022) | each layer = local GIN message passing + global attention, summed; RWSE |

**Tasks** (`src/gtlab/data.py`):

- **NeighborsMatch** (Alon & Yahav 2021). A binary tree of depth r has 2^r leaves, each with a key and a label. The root holds a query key and must output the label of the matching leaf. Every leaf's information has to travel into the root's single vector, so over-squashing grows with r. Chance is 1 / 2^r.
- **Shortest-path distance**. Two nodes of a sparse random graph (20–32 nodes) are marked, and the model reads out at one of them the distance between them (10 classes, 10 = "10 or more"). A 6-layer message-passing network cannot see further than 6 hops.
- **CSL** (Murphy et al. 2019). Ten circular skip-link graphs CSL(41, s): every one is 4-regular with 41 nodes, so 1-WL, and with it every standard message-passing network, gives all ten the same colouring. Train and test graphs are random relabellings of the ten. Chance is 0.10.

**Setup.** 4,000 steps at batch 64, AdamW at 10⁻³ with a cosine schedule. 10,000 training and 1,000 test graphs per task (CSL: 150 and 50 per class). Message-passing networks get depth + 1 layers on NeighborsMatch, which is exactly enough to reach the root from every leaf, and 6 layers on the shortest-path task. One RTX 4050 laptop GPU; the whole benchmark takes 37 minutes.

![Benchmark](docs/benchmark.png)

## 1. Over-squashing: NeighborsMatch

Test accuracy (training accuracy is almost the same in every case: these models fail to *fit*, not to generalise):

| Tree depth r (leaves) | 2 (4) | 3 (8) | 4 (16) | 5 (32) | 6 (64) |
|---|---|---|---|---|---|
| chance | 0.25 | 0.125 | 0.063 | 0.031 | 0.016 |
| GCN | 1.00 | 0.12 | 0.07 | 0.04 | 0.01 |
| GIN | 1.00 | 0.26 | 0.07 | 0.04 | 0.01 |
| GAT | 1.00 | 0.47 | 0.07 | 0.04 | 0.01 |
| GIN + virtual node | 1.00 | 0.28 | 0.07 | 0.02 | 0.01 |
| **Transformer, no PE** | 1.00 | **1.00** | **0.74** | 0.07 | 0.02 |
| GPS (GIN + attention), RWSE | 1.00 | **1.00** | 0.06 | 0.02 | 0.01 |

- **Every message-passing network collapses to chance at depth 3–4**, even though it has exactly enough layers to reach the root. With 16 leaves, the root's 96-dimensional vector would have to hold 16 key–label pairs mixed through four levels of sums; none of the networks learns to do that, and their *training* accuracy drops to chance too. This is over-squashing as Alon & Yahav describe it.
- **A virtual node does not help.** It gives every node a global shortcut, but that shortcut is again one fixed-size vector.
- **GAT lasts longest among MPNNs** (0.47 at depth 3), because attention can choose which child to listen to instead of summing both.
- **The transformer avoids the bottleneck at depths 3–4.** The task is a key lookup, and one attention layer can match the root's query to the right leaf directly, without the tree. But at depths 5–6 it fails to fit the training set as well. That is an optimisation problem at this budget (64-way matching in 4,000 steps), not over-squashing.
- **GPS fails from depth 4**, even though it contains the same attention. Its message-passing branch is summed into every layer, and here it seems to get in the way of learning the lookup. The ablation that would confirm this (GPS without its local branch) was not run.

## 2. Reach: shortest-path distance (6 layers)

| Model | Test accuracy | Accuracy at distance 1–6 | at 7 | at 8 | at 9 | at ≥ 10 |
|---|---|---|---|---|---|---|
| GCN | 0.821 | 1.00 | 0.90 | 0.00 | 0.00 | 0.30 |
| GIN | 0.826 | 1.00 | 0.83 | 0.00 | 0.00 | 0.45 |
| GAT | 0.819 | 1.00 | 0.90 | 0.00 | 0.00 | 0.27 |
| **GIN + virtual node** | **0.999** | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 |
| Transformer, no PE | 0.134 | 0.00–0.90 | 0.00 | 0.00 | 0.00 | 0.00 |
| Transformer + LapPE | 0.224 | 0.16–0.34 | 0.08 | 0.00 | 0.00 | 0.67 |
| Transformer + RWSE | 0.158 | 0.02–0.50 | 0.01 | 0.00 | 0.00 | 0.39 |
| **GPS, RWSE** | **1.000** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- **Plain MPNNs are perfect up to their receptive field and blind past it.** With 6 layers they get every distance from 1 to 6 right. From the read-out node, a target 7 or more hops away is invisible, so they can only guess among the remaining classes, mostly "7". Panel (d) shows the cliff exactly at 6 hops.
- **A virtual node, or global attention on top of message passing, removes the limit.** GIN + virtual node and GPS solve the task almost perfectly at every distance. A likely mechanism: within 6 layers each node can learn its distance to both marked nodes (up to 6), and a global node can then take the minimum of d(s, v) + d(v, t) over all v, which reaches up to 12 hops.
- **A graph transformer without message passing barely learns the task.** It sees the graph only through its node encodings, and neither Laplacian eigenvectors nor random-walk probabilities tell it which nodes are adjacent. Without any encoding it predicts the most common distance. Graph transformers need the structure to come in through attention biases or a local branch, which is what GPS adds.

## 3. Expressive power: CSL graphs

| Model | GCN | GIN | GAT | GIN + VN | GT, no PE | GT + LapPE | **GT + RWSE** | **GPS, RWSE** |
|---|---|---|---|---|---|---|---|---|
| Test accuracy | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 | **1.00** | **1.00** |

- **Every message-passing network is exactly at chance**, as the theory says. All ten graphs are 4-regular, so every node receives the same messages in every layer, whatever the weights.
- **The transformer without encodings is also at chance.** Attention over identical node features is just as blind.
- **Random-walk encodings separate all ten graphs perfectly.** How likely a random walk is to return to its start after t steps depends on the cycles through a node, and so on the skip length.
- **Laplacian eigenvectors failed.** A circulant graph has many repeated eigenvalues, so its eigenvectors are only defined up to a rotation within each eigenspace, not just up to sign. Each relabelling of a graph gives different eigenvectors, and the model cannot learn an invariant from them. Sign flipping in training does not fix this; a basis-invariant encoder (SignNet / BasisNet) would.

## Honest caveats

- **One seed per configuration, one training budget.** The NeighborsMatch failures at depth 5–6 for the transformer and from depth 4 for GPS could move with longer training or tuning. The chance-level MPNN results match the over-squashing literature.
- **Hyperparameters are shared, not tuned per model.** Width 96, learning rate 10⁻³ and 4,000 steps are reasonable for every model, but not optimal for any.
- **Dense, padded graphs.** Everything runs on dense adjacency matrices, which is simple and fast for graphs of up to 127 nodes, but O(N²) in memory. Real graph libraries use sparse scatter operations.
- **Synthetic tasks.** Each task isolates one failure mode. On real benchmarks (molecules, long-range graph benchmark), these effects are mixed with noise and features, and the gaps are much smaller.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                          # 12 tests on CPU
gtlab benchmark --quick                            # smoke run
gtlab benchmark --out docs                         # the run behind this README (~40 min on a laptop GPU)
gtlab benchmark --out docs --only csl              # re-run one stage; merged into results.json
```

```python
from gtlab.data import csl
from gtlab.train import train
tr, te = csl(150), csl(50, seed=1)
model, info = train("gps", tr, te, pe="rwse", layers=4, steps=4000)
print(info["test_acc"])
```

## Layout

```
src/gtlab/
  data.py         NeighborsMatch trees, shortest-path graphs, CSL graphs; Laplacian and random-walk encodings
  models.py       GCN, GIN, GAT, virtual node, graph transformer, GPS on dense padded batches
  train.py        training loop and accuracy
  experiments.py  the benchmark stages
  cli.py          `gtlab benchmark` and the figure
tests/test_gtlab.py
```

## References

- Kipf, Welling. *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017.
- Xu, Hu, Leskovec, Jegelka. *How Powerful are Graph Neural Networks?*, ICLR 2019.
- Veličković et al. *Graph Attention Networks*, ICLR 2018.
- Gilmer et al. *Neural Message Passing for Quantum Chemistry*, ICML 2017.
- Alon, Yahav. *On the Bottleneck of Graph Neural Networks and its Practical Implications*, ICLR 2021.
- Murphy, Srinivasan, Rao, Ribeiro. *Relational Pooling for Graph Representations*, ICML 2019.
- Dwivedi, Bresson. *A Generalization of Transformer Networks to Graphs*, 2021.
- Dwivedi et al. *Graph Neural Networks with Learnable Structural and Positional Representations* (RWSE), ICLR 2022.
- Rampášek et al. *Recipe for a General, Powerful, Scalable Graph Transformer* (GPS), NeurIPS 2022.
- Lim et al. *Sign and Basis Invariant Networks for Spectral Graph Representation Learning*, ICLR 2023.
