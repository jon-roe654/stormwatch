"""Dawid-Skene EM for disagreeing expert ratings, plus Krippendorff's alpha (SPEC 6.3, I4).

Problem: several arborists rate trees 1-4 and disagree. Estimate each tree's true class,
each rater's confusion matrix, and how much raters agree at all.

Idea (Dawid & Skene 1979): latent true class z_i with prior pi; rater r reports label l
for class c with probability theta_r[c, l]. EM:
  E-step: T_ic proportional to pi_c prod over i's ratings (r, l) of theta_r[c, l];
  M-step: pi_c = mean_i T_ic; theta_r[c, l] = sum of T_ic over i's ratings by r with
          label l, normalised over l (a small smoothing count keeps rows defined).
Initialised from (soft) majority vote; stops when the log-likelihood gain < DS_TOL.
Krippendorff's alpha (nominal or ordinal/interval metric) = 1 - D_observed / D_expected
from the coincidence matrix.

Time: O(iterations * (R_total K + R K^2)) for R_total ratings, R raters, K classes.
Space: O(N K + R K^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stormwatch import config

SMOOTH = 1e-2  # pseudo-count per confusion cell


@dataclass(frozen=True)
class DSResult:
    tree_ids: np.ndarray  # (N,)
    posterior: np.ndarray  # (N, K) P(true class | ratings)
    confusion: np.ndarray  # (R, K, K) theta[r, true, label]
    prior: np.ndarray  # (K,)
    rater_ids: np.ndarray  # (R,)
    log_likelihood: float
    iterations: int

    def entropy(self) -> np.ndarray:
        p = np.clip(self.posterior, 1e-12, 1)
        return -(p * np.log(p)).sum(1)

    def reliability(self) -> np.ndarray:
        """Per rater: prior-weighted probability of reporting the true class."""
        return np.einsum("k,rkk->r", self.prior, self.confusion)


def dawid_skene(ratings: pd.DataFrame, k: int = config.N_RISK_CLASSES) -> DSResult:
    """ratings: columns tree_id, rater_id, label in 1..k."""
    trees, ti = np.unique(ratings["tree_id"].to_numpy(), return_inverse=True)
    raters, ri = np.unique(ratings["rater_id"].to_numpy(), return_inverse=True)
    lab = ratings["label"].to_numpy().astype(int) - 1
    if lab.min() < 0 or lab.max() >= k:
        raise ValueError(f"labels must be in 1..{k}")
    n, r = len(trees), len(raters)
    T = np.full((n, k), SMOOTH)
    np.add.at(T, (ti, lab), 1.0)  # majority-vote initialisation
    T /= T.sum(1, keepdims=True)
    prev, it, ll = -np.inf, 0, -np.inf
    for it in range(1, config.DS_MAX_ITER + 1):
        prior = T.mean(0)
        theta = np.full((r, k, k), SMOOTH)
        np.add.at(theta, (ri, slice(None), lab), T[ti])  # theta[r, :, l] += T_i
        theta /= theta.sum(2, keepdims=True)
        log_t = np.tile(np.log(prior), (n, 1))
        np.add.at(log_t, ti, np.log(theta[ri, :, lab]))
        m = log_t.max(1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(log_t - m).sum(1))).sum())
        T = np.exp(log_t - m)
        T /= T.sum(1, keepdims=True)
        if ll - prev < config.DS_TOL:
            break
        prev = ll
    return DSResult(trees, T, theta, T.mean(0), raters, ll, it)


def krippendorff_alpha(ratings: pd.DataFrame, metric: str = "ordinal") -> float:
    """Krippendorff's alpha over units with >= 2 ratings. metric: nominal | ordinal
    (ordinal uses the rank-based distance) | interval."""
    vals = np.sort(ratings["label"].unique())
    pos = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for _, g in ratings.groupby("tree_id"):
        labs = g["label"].to_numpy()
        m = len(labs)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[pos[labs[a]], pos[labs[b]]] += 1.0 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    if metric == "nominal":
        d = 1.0 - np.eye(len(vals))
    elif metric == "interval":
        d = (vals[:, None] - vals[None, :]).astype(float) ** 2
    elif metric == "ordinal":
        d = np.zeros((len(vals), len(vals)))
        for i in range(len(vals)):
            for j in range(len(vals)):
                lo, hi = min(i, j), max(i, j)
                d[i, j] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    else:
        raise ValueError(f"unknown metric {metric!r}")
    d_o = (o * d).sum() / n
    d_e = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return float(1.0 - d_o / d_e) if d_e > 0 else 1.0
