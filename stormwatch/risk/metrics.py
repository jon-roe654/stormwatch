"""Probability-quality metrics: Brier, ECE, reliability bins, AUROC (SPEC 6.1, E9).

Problem: judge whether predicted fall probabilities are well ranked (AUROC) and honest
(calibration: of trees given p = 0.1, about 10% should fall).

Idea: Brier = mean (p - y)^2. ECE = sum over equal-width bins of |bin| / N x
|mean p - mean y|. AUROC by the rank-sum (Mann-Whitney) identity with tie-averaged ranks:
AUROC = (R_pos - n_pos (n_pos + 1) / 2) / (n_pos n_neg).

Time: O(N log N) (sorting for ranks); O(N) for the rest. Space: O(N).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stormwatch import config


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = config.N_CALIBRATION_BINS,
                ) -> pd.DataFrame:
    """Per equal-width bin: count, mean predicted, observed frequency."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": idx, "p": p, "y": y})
    out = df.groupby("bin").agg(n=("p", "size"), mean_p=("p", "mean"), freq=("y", "mean"))
    out = out.reindex(range(bins))
    out["n"] = out["n"].fillna(0).astype(int)
    out["lo"] = np.arange(bins) / bins
    return out.reset_index()


def ece(p: np.ndarray, y: np.ndarray, bins: int = config.N_CALIBRATION_BINS) -> float:
    r = reliability(p, y, bins)
    r = r[r["n"] > 0]
    return float((r["n"] * (r["mean_p"] - r["freq"]).abs()).sum() / r["n"].sum())


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve; NaN if only one class is present."""
    p, y = np.asarray(p, float), np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
