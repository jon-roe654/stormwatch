"""Fall-probability model p_i(t) (SPEC 6.1).

Problem: the probability that tree i falls in hour t, calibrated, from census traits,
weather and complaint signals.

Idea, three layers sharing one predict_proba interface:
  1. PhysicsPrior: p = sigmoid(a + b (gust - g_species) + c rain72 + d (log girth - ref)),
     hand-set coefficients in config (cold start; no data needed).
  2. GBMFallModel: LightGBM on case-control samples (CASE_CONTROL_RATIO negatives per
     positive) with monotone-increasing constraints on gust, wind and rain. Case-control
     sampling inflates the base rate by ~1/sampling-fraction; the intercept is corrected
     by log(sampling fraction) (prior correction) before calibration.
  3. Isotonic calibration (pool-adjacent-violators via scikit-learn) fitted on a held-out
     storm, applied on top of either model.
storm_probability() turns hourly hazards into P(fall before hour T) = 1 - prod(1 - p_t).

Time: prior O(N); LightGBM training O(trees * N log N); isotonic O(N log N).
Space: O(N).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from stormwatch import config
from stormwatch.risk.features import FEATURES, MONOTONE


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class PhysicsPrior:
    """Hand-set logistic prior; needs gust_excess and rain72_mm (girth optional)."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        girth = X["girth_cm"] if "girth_cm" in X else pd.Series(np.nan, index=X.index)
        log_g = np.log(girth.astype(float).clip(lower=1)).fillna(config.PRIOR_LOG_GIRTH_REF)
        z = (config.PRIOR_A + config.PRIOR_B * X["gust_excess"] + config.PRIOR_C * X["rain72_mm"]
             + config.PRIOR_D * (log_g - config.PRIOR_LOG_GIRTH_REF))
        return _sigmoid(np.asarray(z, dtype=float))


def case_control(df: pd.DataFrame, ratio: int = config.CASE_CONTROL_RATIO,
                 seed: int = 0) -> tuple[pd.DataFrame, float]:
    """All positives + `ratio` random negatives per positive; returns (sample, neg fraction)."""
    pos, neg = df[df["fell"] == 1], df[df["fell"] == 0]
    k = min(len(neg), max(1, ratio * len(pos)))
    frac = k / len(neg) if len(neg) else 1.0
    return pd.concat([pos, neg.sample(k, random_state=seed)]).reset_index(drop=True), frac


class GBMFallModel:
    """LightGBM with monotone constraints, trained on case-control samples."""

    def __init__(self, features: list[str] | None = None) -> None:
        self.features = features or list(FEATURES)
        self.model = None
        self.log_frac = 0.0

    def fit(self, df: pd.DataFrame, seed: int = 0) -> GBMFallModel:
        import lightgbm as lgb

        sample, frac = case_control(df, seed=seed)
        mono = [MONOTONE.get(f, 0) for f in self.features]
        self.model = lgb.LGBMClassifier(monotone_constraints=mono, **config.LGBM_PARAMS)
        self.model.fit(sample[self.features], sample["fell"])
        self.log_frac = float(np.log(frac))  # undo the inflated base rate
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit the model first")
        raw = self.model.predict_proba(X[self.features])[:, 1]
        logit = np.log(np.clip(raw, 1e-12, 1 - 1e-12)) - np.log(np.clip(1 - raw, 1e-12, 1))
        return _sigmoid(logit + self.log_frac)


class Calibrated:
    """Isotonic regression on top of a base model's probabilities."""

    def __init__(self, base) -> None:
        self.base = base
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Calibrated:
        self.iso.fit(self.base.predict_proba(X), np.asarray(y, dtype=float))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.iso.predict(self.base.predict_proba(X))


def storm_probability(rows: pd.DataFrame, p_hour: np.ndarray, until_hour: int | None = None,
                      ) -> pd.Series:
    """Per tree: P(fall by until_hour) = 1 - prod over hours of (1 - p_t)."""
    d = rows[["tree_id", "hour"]].copy()
    d["log_survive"] = np.log1p(-np.clip(p_hour, 0, 1 - 1e-12))
    if until_hour is not None:
        d = d[d["hour"] <= until_hour]
    return 1.0 - np.exp(d.groupby("tree_id")["log_survive"].sum())
