"""Risk pipeline: build labelled rows, leave-one-storm-out predictions (SPEC 6.1, E8 / E9).

Problem: produce honest out-of-sample hourly fall probabilities for every storm, for the
calibration study, the abstention study and the replay simulator.

Idea: for test storm s, train LightGBM on every storm except s and a calibration storm c
(the next storm id, cyclically), fit isotonic calibration on c, predict on s. The physics
prior needs no training. Storm-level probability = 1 - prod_t (1 - p_t). Data are the
SYNTHETIC storms from io/synth_storms.py until real fall records exist.

Time: S folds x LightGBM training. Space: O(S H T) rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.risk.fall_model import Calibrated, GBMFallModel, PhysicsPrior, storm_probability
from stormwatch.risk.features import hourly_features, label_falls, static_features

MODELS = ("prior", "gbm", "gbm_isotonic")


def load_synthetic() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(trees, synth_storm_weather, synth_falls) from data/processed."""
    p = config.DATA_PROCESSED
    return (pd.read_parquet(p / "trees.parquet"), pd.read_parquet(p / "synth_storm_weather.parquet"),
            pd.read_parquet(p / "synth_falls.parquet"))


def labelled_rows(trees: pd.DataFrame, weather: pd.DataFrame, falls: pd.DataFrame) -> pd.DataFrame:
    """One row per (storm, tree, hour) up to and including the hour the tree fell."""
    st = static_features(trees)
    parts = [label_falls(hourly_features(st, w), falls) for _, w in weather.groupby("storm_id")]
    return pd.concat(parts, ignore_index=True)


def loso_predictions(rows: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """rows + columns p_prior, p_gbm, p_gbm_isotonic (each storm predicted out of sample)."""
    storms = sorted(rows["storm_id"].unique())
    if len(storms) < 3:
        raise ValueError("leave-one-storm-out needs at least 3 storms")
    out = []
    prior = PhysicsPrior()
    for k, s in enumerate(storms):
        cal = storms[(k + 1) % len(storms)]
        train = rows[~rows["storm_id"].isin([s, cal])]
        gbm = GBMFallModel().fit(train, seed=seed)
        iso = Calibrated(gbm).fit(rows[rows["storm_id"] == cal], rows.loc[rows["storm_id"] == cal,
                                                                            "fell"])
        test = rows[rows["storm_id"] == s].copy()
        test["p_prior"] = prior.predict_proba(test)
        test["p_gbm"] = gbm.predict_proba(test)
        test["p_gbm_isotonic"] = iso.predict_proba(test)
        test["calibration_storm"] = cal
        out.append(test)
    return pd.concat(out, ignore_index=True)


def storm_level(pred: pd.DataFrame, model: str = "gbm_isotonic",
                until_hour: int | None = None) -> pd.DataFrame:
    """Per (storm, tree): p_storm = P(fall by until_hour) and fell (ever, in the storm)."""
    parts = []
    for s, g in pred.groupby("storm_id"):
        p = storm_probability(g, g[f"p_{model}"].to_numpy(), until_hour)
        fell = g.groupby("tree_id")["fell"].max()
        parts.append(pd.DataFrame({"storm_id": s, "tree_id": p.index, "p_storm": p.to_numpy(),
                                   "fell": fell.reindex(p.index).to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def zone_of(trees: pd.DataFrame, n_zones: int = 4) -> pd.Series:
    """Spatial blocks for leave-one-zone-out CV: equal-count longitude strips."""
    q = np.quantile(trees["lon"], np.linspace(0, 1, n_zones + 1)[1:-1])
    return pd.Series(np.searchsorted(q, trees["lon"].to_numpy()), index=trees["tree_id"].to_numpy())


RISK_FILE = "synth_risk.parquet"


def load_risk() -> pd.DataFrame:
    """Saved hourly out-of-sample predictions (run `python -m stormwatch.risk.pipeline`)."""
    return pd.read_parquet(config.DATA_PROCESSED / RISK_FILE)


def main() -> int:
    try:
        trees, weather, falls = load_synthetic()
    except FileNotFoundError:
        print("run `make data` and `make storms` first")
        return 1
    pred = loso_predictions(labelled_rows(trees, weather, falls))
    cols = ["storm_id", "tree_id", "hour", "fell", "gust_ms"] + [f"p_{m}" for m in MODELS]
    pred[cols].to_parquet(config.DATA_PROCESSED / RISK_FILE, index=False)
    print(f"wrote data/processed/{RISK_FILE}: {len(pred):,} SYNTHETIC-storm predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
