"""Conformal screening variants for storm-to-storm shift (E8; Phase 2c).

Problem: the pooled Mondrian screen (abstain.SplitConformal) calibrates on every other
storm as if all storms were exchangeable. They are not: a 118 km/h storm fells far more
trees than an 83 km/h one, so one threshold is too loose for mild storms and too tight
for severe ones (E8: recall 84%, but ~85% of trees screened in).

Idea, two variants (both class-conditional / Mondrian, nonconformity 1 - p_hat(y)):
  SEVERITY  Mondrian by storm-severity group: calibration storms are split into gust
            terciles (by peak gust); the test storm is calibrated only on storms in its
            own tercile (falling back to all storms when its group has no positives).
  WEIGHTED  weighted conformal under covariate shift (Tibshirani, Foygel Barber, Candes
            & Ramdas 2019): calibration point i gets weight w(x_i) = P(test | x) /
            P(cal | x), from a logistic classifier (fit by hand, Newton's method) that
            separates calibration rows from test rows on features of logit p. The test
            point's threshold is the (1 - alpha) quantile of the weighted calibration
            scores plus a point mass w(x) at +infinity.

Time: severity O(n log n); weighted O(n log n) sort + O(n f^2) per Newton step for the
classifier + O(m log n) thresholds for m test points. Space: O(n + m).
"""

from __future__ import annotations

import numpy as np

from stormwatch import config
from stormwatch.risk.abstain import SplitConformal


def gust_tercile(peak_gust: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Group 0/1/2 of each storm's peak gust given the two tercile edges."""
    return np.searchsorted(edges, np.asarray(peak_gust, float), side="right")


def severity_sets(p_cal: np.ndarray, y_cal: np.ndarray, g_cal: np.ndarray,
                  p_test: np.ndarray, g_test: int,
                  alpha: float = config.ALPHA) -> np.ndarray:
    """(m, 2) sets for a test storm in severity group g_test, Mondrian within the group."""
    y_cal = np.asarray(y_cal, bool)
    same = np.asarray(g_cal) == g_test
    if not (same & y_cal).any() or not (same & ~y_cal).any():
        same = np.ones_like(same)  # group too small: use every calibration storm
    sc = SplitConformal(alpha=alpha, mondrian=True).fit(p_cal[same], y_cal[same])
    return sc.sets(p_test)


def _features(p: np.ndarray) -> np.ndarray:
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    z = (z - config.CONFORMAL_Z_CENTER) / config.CONFORMAL_Z_SCALE
    return np.column_stack([np.ones_like(z), z, z * z])


def fit_logistic(X: np.ndarray, t: np.ndarray, iters: int = config.LOGIT_NEWTON_ITERS,
                 ridge: float = config.LOGIT_RIDGE) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method; returns coefficients."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        grad = X.T @ (mu - t) + ridge * beta
        hess = (X * (mu * (1 - mu))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def shift_weights(p_cal: np.ndarray, p_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Likelihood-ratio weights P(test|x)/P(cal|x) for calibration and test points."""
    X = np.vstack([_features(p_cal), _features(p_test)])
    t = np.r_[np.zeros(len(p_cal)), np.ones(len(p_test))]
    beta = fit_logistic(X, t)
    odds = np.exp(np.clip(X @ beta, -config.LOGIT_CLIP, config.LOGIT_CLIP))
    odds *= len(p_cal) / len(p_test)  # remove the class-size prior from the odds
    return odds[: len(p_cal)], odds[len(p_cal):]


def weighted_threshold(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray,
                       alpha: float) -> np.ndarray:
    """Per test point: (1 - alpha) quantile of sum_i w_i delta(s_i) + w_x delta(+inf),
    normalised. Returns +inf where the calibration mass cannot reach the level."""
    order = np.argsort(scores)
    s, cum = scores[order], np.cumsum(w_cal[order])
    target = (1 - alpha) * (cum[-1] + w_test)
    idx = np.searchsorted(cum, target, side="left")
    out = np.full(len(w_test), np.inf)
    ok = idx < len(s)
    out[ok] = s[idx[ok]]
    return out


def weighted_sets(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray,
                  alpha: float = config.ALPHA) -> np.ndarray:
    """(m, 2) sets from weighted Mondrian conformal under covariate shift."""
    p_cal, y_cal, p_test = np.asarray(p_cal, float), np.asarray(y_cal, bool), np.asarray(
        p_test, float)
    w_cal, w_test = shift_weights(p_cal, p_test)
    scores = np.where(y_cal, 1 - p_cal, p_cal)
    q_low = weighted_threshold(scores[~y_cal], w_cal[~y_cal], w_test, alpha)
    q_high = weighted_threshold(scores[y_cal], w_cal[y_cal], w_test, alpha)
    return np.column_stack([p_test <= q_low, 1 - p_test <= q_high])
