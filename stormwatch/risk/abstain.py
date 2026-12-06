"""Abstention: which trees go to a senior arborist instead of the optimiser (SPEC 6.4).

Problem: never let the planner act on a risk estimate we cannot vouch for.

Idea: split conformal prediction over the two classes {low, high} (high = fell / storm
probability above HIGH_RISK_P). Nonconformity s(x, y) = 1 - p_hat(y | x). On a held-out
calibration storm, q_hat = the ceil((n + 1)(1 - alpha)) / n empirical quantile of the true
labels' scores; the prediction set {y : s(x, y) <= q_hat} then contains the true class with
probability >= 1 - alpha, IF calibration and test points are exchangeable. Storms differ,
so this guarantee weakens under storm-to-storm shift; E8 measures the empirical coverage.
Rare positives make marginal coverage meaningless (a 1% fall rate is "covered" by always
predicting low), so the default is Mondrian (class-conditional) conformal: one q_hat per
class, calibrated on that class's points only, which gives P(y in set | y = c) >= 1 - alpha
for EACH class c (Vovk et al. 2005). Calibration pools all other storms
(leave-one-storm-out), which is closer to exchangeable than any single storm.
Two uses of the sets:
  SCREEN     a tree whose set contains "high" stays in the planner's candidate pool. With
             Mondrian calibration this pool contains >= 1 - alpha of the trees that will
             fall (a recall guarantee under exchangeability), while trees whose set is
             {low} alone are screened out. A tree fall is largely chance (aleatoric), so a
             {low, high} set is the normal case for a risky tree, NOT a reason to abstain.
  ABSTAIN    the set is EMPTY: no class is plausible, the signature of a tree unlike the
             calibration storms (epistemic: out of distribution).
A tree abstains (reason codes, in priority order) if:
  CONFORMAL  its prediction set is empty;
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


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha)) / n empirical quantile (1.0 if n is too small)."""
    n = len(scores)
    if n == 0:
        raise ValueError("need calibration points")
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return 1.0  # too few points for this alpha: the set must contain the class
    return float(np.quantile(scores, level, method="higher"))


class SplitConformal:
    """Binary split-conformal classifier on top of probabilities p = P(high).

    mondrian=True (default) calibrates one threshold per class (class-conditional
    coverage); mondrian=False is the plain marginal version."""

    def __init__(self, alpha: float = config.ALPHA, mondrian: bool = True) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.mondrian = mondrian
        self.q_low: float | None = None
        self.q_high: float | None = None

    @property
    def q_hat(self) -> float | None:
        """Marginal threshold (the larger per-class one in Mondrian mode)."""
        if self.q_low is None:
            return None
        return max(self.q_low, self.q_high)

    def fit(self, p_high: np.ndarray, y: np.ndarray) -> SplitConformal:
        p_high, y = np.asarray(p_high, float), np.asarray(y).astype(bool)
        scores = np.where(y, 1 - p_high, p_high)  # 1 - p_hat(true class)
        if self.mondrian:
            self.q_low = conformal_quantile(scores[~y], self.alpha) if (~y).any() else 1.0
            self.q_high = conformal_quantile(scores[y], self.alpha) if y.any() else 1.0
        else:
            self.q_low = self.q_high = conformal_quantile(scores, self.alpha)
        return self

    def sets(self, p_high: np.ndarray) -> np.ndarray:
        """(n, 2) bool: [low in set, high in set]."""
        if self.q_low is None:
            raise RuntimeError("fit first")
        p_high = np.asarray(p_high, float)
        return np.column_stack([p_high <= self.q_low, 1 - p_high <= self.q_high])

    def coverage(self, p_high: np.ndarray, y: np.ndarray, cls: bool | None = None) -> float:
        """Share of points whose set holds the true class (only class cls if given)."""
        s = self.sets(p_high)
        y = np.asarray(y).astype(bool)
        hit = np.where(y, s[:, 1], s[:, 0])
        if cls is not None:
            hit = hit[y == cls]
        return float(np.mean(hit)) if len(hit) else float("nan")


def abstain(
    tree_ids: np.ndarray,
    conformal_sets: np.ndarray,
    ds_entropy: pd.Series | None = None,
    resolver_review: pd.Series | None = None,
    dq_flag: pd.Series | None = None,
) -> pd.DataFrame:
    """One row per tree: abstain flag, the first reason code that applies (or ""), and
    screened_in (the conformal set contains "high": keep in the candidate pool)."""
    ids = pd.Index(np.asarray(tree_ids), name="tree_id")
    checks = {
        "CONFORMAL": pd.Series(~conformal_sets[:, 0] & ~conformal_sets[:, 1], index=ids),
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
                         "reason": reason.to_numpy(),
                         "screened_in": np.asarray(conformal_sets[:, 1], dtype=bool)})
