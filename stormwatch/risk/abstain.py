"""Abstention: which trees go to a senior arborist instead of the optimiser (SPEC 6.4).

Problem: never let the planner act on a risk estimate we cannot vouch for.

Idea: split conformal prediction over the two classes {low, high} (high = fell / storm
probability above HIGH_RISK_P). Nonconformity s(x, y) = 1 - p_hat(y | x). On a held-out
calibration storm, q_hat = the ceil((n + 1)(1 - alpha)) / n empirical quantile of the true
labels' scores; the prediction set {y : s(x, y) <= q_hat} then contains the true class with
probability >= 1 - alpha, IF calibration and test points are exchangeable. Storms differ,
so this guarantee weakens under storm-to-storm shift; E8 measures the empirical coverage.
A tree abstains (reason codes, in priority order) if:
  CONFORMAL  its prediction set is not a single class: {low, high} (the model cannot
             tell) or empty (no class is plausible, typical under storm shift);
  RATERS     Dawid-Skene posterior entropy > DS_ENTROPY_TAU (experts disagree);
  RESOLVER   the complaint resolver flagged it for review;
  DATA       census data-quality flag (species unknown and girth missing).

Time: O(n log n) calibration, O(1) per prediction. Space: O(n).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stormwatch import config

REASONS = ("CONFORMAL", "RATERS", "RESOLVER", "DATA")


class SplitConformal:
    """Binary split-conformal classifier on top of probabilities p = P(high)."""

    def __init__(self, alpha: float = config.ALPHA) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q_hat: float | None = None

    def fit(self, p_high: np.ndarray, y: np.ndarray) -> SplitConformal:
        p_high, y = np.asarray(p_high, float), np.asarray(y).astype(bool)
        scores = np.where(y, 1 - p_high, p_high)  # 1 - p_hat(true class)
        n = len(scores)
        if n == 0:
            raise ValueError("need calibration points")
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def sets(self, p_high: np.ndarray) -> np.ndarray:
        """(n, 2) bool: [low in set, high in set]."""
        if self.q_hat is None:
            raise RuntimeError("fit first")
        p_high = np.asarray(p_high, float)
        return np.column_stack([p_high <= self.q_hat, 1 - p_high <= self.q_hat])

    def coverage(self, p_high: np.ndarray, y: np.ndarray) -> float:
        s = self.sets(p_high)
        y = np.asarray(y).astype(bool)
        return float(np.mean(np.where(y, s[:, 1], s[:, 0])))


def abstain(
    tree_ids: np.ndarray,
    conformal_sets: np.ndarray,
    ds_entropy: pd.Series | None = None,
    resolver_review: pd.Series | None = None,
    dq_flag: pd.Series | None = None,
) -> pd.DataFrame:
    """One row per tree: abstain flag and the first reason code that applies (or "")."""
    ids = pd.Index(np.asarray(tree_ids), name="tree_id")
    checks = {
        "CONFORMAL": pd.Series(conformal_sets[:, 0] == conformal_sets[:, 1], index=ids),
        "RATERS": (ds_entropy.reindex(ids) > config.DS_ENTROPY_TAU) if ds_entropy is not None
        else pd.Series(False, index=ids),
        "RESOLVER": resolver_review.reindex(ids).fillna(False).astype(bool)
        if resolver_review is not None else pd.Series(False, index=ids),
        "DATA": dq_flag.reindex(ids).fillna(False).astype(bool) if dq_flag is not None
        else pd.Series(False, index=ids),
    }
    reason = pd.Series("", index=ids)
    for code in reversed(REASONS):  # earlier codes overwrite later ones
        reason[checks[code].fillna(False).to_numpy()] = code
    return pd.DataFrame({"tree_id": ids, "abstain": reason.to_numpy() != "",
                         "reason": reason.to_numpy()})
