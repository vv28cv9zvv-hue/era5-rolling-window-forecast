"""Pure-numpy inference for the exported gradient-boosting models.

The models were trained with a histogram GBDT whose trees are stored level by level:
for every level there are three arrays (feature index, bin threshold, leaf value).
Split nodes carry value 0 and leaves carry the value, so prediction is a level-wise walk
that accumulates the value of every node it passes through.

Only numpy is required, which keeps the demo runnable on any laptop (no GPU, no LightGBM).
"""
from __future__ import annotations

import pickle
import numpy as np


class GBDT:
    """A fitted tree ensemble loaded from a ``.pkl`` produced by the training code."""

    def __init__(self, path: str):
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        state = obj["state"]
        self.name = obj.get("params", {}).get("name", path.split("/")[-1])
        self.features: list[str] = obj["features"]
        self.edges: np.ndarray = state["edges"]          # [n_features, n_bins - 1]
        self.base: float = float(state["base"])
        self.trees: list = state["trees"]                # [tree][level] -> (feat, thr, leaf)
        self.task: str = state.get("task", "regression")

    # ------------------------------------------------------------------ helpers
    def _bin(self, X: np.ndarray) -> np.ndarray:
        """Quantile-bin every column with the training-time bin edges."""
        Xb = np.empty(X.shape, dtype=np.int16)
        for j in range(X.shape[1]):
            Xb[:, j] = np.searchsorted(self.edges[j], X[:, j], side="left").astype(np.int16)
        return Xb

    # ------------------------------------------------------------------ predict
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Xb = self._bin(X)
        n = X.shape[0]
        rows = np.arange(n)
        out = np.full(n, self.base, dtype=np.float64)
        for tree in self.trees:
            node = np.zeros(n, dtype=np.int64)
            for feat, thr, leaf in tree:
                if leaf.size == 0:
                    continue
                fi = feat[node]
                np.maximum(fi, 0, out=fi)
                out += leaf[node]
                go_left = Xb[rows, fi] <= thr[node]
                node = node * 2 + (~go_left).astype(np.int64)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.decision_function(X)
        if self.task == "classification":
            return (raw > 0).astype(int)
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1.0 - p, p])


def load(path: str) -> GBDT:
    return GBDT(path)
