"""Graph neural network challenger: a relational GraphSAGE in plain PyTorch.

It sees the same accounts, the same links and the same time splits as the tree model, but it is
given no hand-built neighbour features. Whatever it knows about the network, it learned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from .features import TABULAR_FEATURES
from .graph import TYPE_WEIGHT, adjacency
from .model import fit_thresholds

RELATIONS = list(TYPE_WEIGHT)
HIDDEN, DROPOUT, LR, MAX_EPOCHS, CHECK_EVERY = 48, 0.3, 5e-3, 150, 10


def relation_matrices(ids: pd.Index, links: pd.DataFrame) -> dict[str, sparse.csr_matrix]:
    """One row-normalised account-to-account matrix per link type, favouring rarer shared entities."""
    _, usable = adjacency(ids, links)
    out, n = {}, len(ids)
    for r in RELATIONS:
        u = usable[usable.etype == r]
        if u.empty:
            out[r] = sparse.csr_matrix((n, n), dtype=np.float32)
            continue
        ent = pd.factorize(u.entity)[0]
        w = 1.0 / (u.degree.to_numpy(float) - 1)
        B = sparse.csr_matrix((np.sqrt(w), (u["row"], ent)), shape=(n, ent.max() + 1))
        A = (B @ B.T).tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
        total = np.asarray(A.sum(axis=1)).ravel()
        out[r] = (sparse.diags(1 / np.where(total > 0, total, 1)) @ A).tocsr().astype(np.float32)
    return out


def _tensor(m: sparse.csr_matrix) -> torch.Tensor:
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)), torch.from_numpy(m.indices.astype(np.int64)),
                                   torch.from_numpy(m.data), size=m.shape)


@dataclass
class Graph:
    """One snapshot: every account's own features, plus its links by type."""
    frame: pd.DataFrame
    rel: dict[str, sparse.csr_matrix]

    @classmethod
    def build(cls, frame: pd.DataFrame, links: pd.DataFrame) -> "Graph":
        return cls(frame, relation_matrices(frame.index, links))


class RelationalSAGE(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.inp = nn.Linear(n_in, HIDDEN)
        self.self_ = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(2))
        self.nbr = nn.ModuleList(nn.ModuleList(nn.Linear(HIDDEN, HIDDEN, bias=False) for _ in RELATIONS) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in range(2))
        self.out = nn.Linear(HIDDEN, 1)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, rel):
        h = torch.relu(self.inp(self.drop(x)))
        for own, nbr, norm in zip(self.self_, self.nbr, self.norm):
            msg = own(h) + sum(w(a @ h) for w, a in zip(nbr, rel))
            h = h + self.drop(torch.relu(norm(msg)))
        return self.out(h).squeeze(1)


@dataclass
class GNNModel:
    features: list[str] = field(default_factory=lambda: list(TABULAR_FEATURES))
    seeds: int = 3
    nets: list = field(default_factory=list)
    epochs: int = 0
    calibrator: LogisticRegression | None = None
    thresholds: dict[str, float] = field(default_factory=dict)

    def _x(self, f: pd.DataFrame) -> np.ndarray:
        raw = f[self.features].astype(float)
        z = np.nan_to_num(self.scaler.transform(raw), nan=0.0)
        return np.hstack([z, raw.isna().to_numpy(float), [[1.0]] * len(f)]).astype(np.float32)

    def _prepare(self, g: Graph, table: pd.DataFrame | None = None):
        x, rel = torch.from_numpy(self._x(g.frame)), [_tensor(g.rel[r]) for r in RELATIONS]
        if table is None:
            return x, rel
        return x, rel, torch.from_numpy(g.frame.index.get_indexer(table.index)), torch.tensor(table.is_fraud.to_numpy(np.float32))

    def _train(self, batches, epochs, seed, check=None):
        torch.manual_seed(seed)
        net = RelationalSAGE(batches[0][0].shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
        best = (-1.0, epochs)
        for ep in range(1, epochs + 1):
            net.train()
            for x, rel, idx, y in batches:
                opt.zero_grad()
                loss_fn(net(x, rel)[idx], y).backward()
                opt.step()
            if check is not None and ep % CHECK_EVERY == 0:
                net.eval()
                with torch.no_grad():
                    x, rel, idx, y = check
                    best = max(best, (average_precision_score(y, net(x, rel)[idx]), ep))
        return net.eval(), best[1]

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, graphs: dict[float, Graph], threads: int = 4) -> "GNNModel":
        torch.set_num_threads(threads)
        self.scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0).fit(train[self.features].astype(float))
        batches = [self._prepare(graphs[d], t) for d, t in train.groupby("as_of")]
        # Pick the training length on the last training cohort, then retrain on all of them. The
        # validation split stays reserved for calibration and thresholds, as for the tree models.
        _, self.epochs = self._train(batches[:-1], MAX_EPOCHS, 0, check=batches[-1])
        self.nets = [self._train(batches, self.epochs, s)[0] for s in range(self.seeds)]
        self.calibrator = LogisticRegression(C=1e4).fit(self.margin(val, graphs).reshape(-1, 1), val.is_fraud)
        self.thresholds = fit_thresholds(self.predict(val, graphs), val.is_fraud.to_numpy())
        return self

    def margin(self, table: pd.DataFrame, graphs: dict[float, Graph]) -> np.ndarray:
        out = pd.Series(0.0, index=table.index)
        for d, t in table.groupby("as_of"):
            x, rel, idx, _ = self._prepare(graphs[d], t)
            with torch.no_grad():
                out[t.index] = np.mean([net(x, rel)[idx].numpy() for net in self.nets], axis=0)
        return out.to_numpy()

    def predict(self, table: pd.DataFrame, graphs: dict[float, Graph]) -> np.ndarray:
        return self.calibrator.predict_proba(self.margin(table, graphs).reshape(-1, 1))[:, 1]


def blend(tree_val, gnn_val, y_val, tree_test, gnn_test) -> tuple[np.ndarray, dict[str, float]]:
    """Two-input logistic blend of tree and GNN margins, fitted on validation."""
    m = LogisticRegression(C=1.0).fit(np.c_[tree_val, gnn_val], y_val)
    p = lambda a, b: m.predict_proba(np.c_[a, b])[:, 1]  # noqa: E731
    return p(tree_test, gnn_test), fit_thresholds(p(tree_val, gnn_val), np.asarray(y_val))
