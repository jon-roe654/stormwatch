"""SYNTHETIC storms, tree falls and arborist ratings (stand-ins for SPEC 6 / 7 data).

Problem: the fall model, calibration, Dawid-Skene and the replay simulator need historical
storms with matched fall events and expert ratings. None exist in data/raw, so this module
generates them with a known hidden truth. Every output file is named synth_*.

Idea: each storm is an hourly gust / rain profile over SYNTH_STORM_HOURS hours (a bump
peaking at SYNTH_STORM_PEAK_HOUR). Each tree has hidden traits (synth_exposure: local gust
multiplier; synth_defect: rot / lean the census does not record). The TRUE hourly fall
hazard is
    logit h = -9.5 + 0.25 (gust * (1 + 0.25 exposure) - g_true[class]) + 0.03 rain72
              + 1.4 defect
deliberately different from the hand-set prior in config (PRIOR_*), so a learned model has
something to gain. A tree falls at most once per storm. Raters see the tree's true risk
class (quartile of its hazard at a reference gust) through their own confusion matrices.

Time: O(S H T) for S storms, H hours, T trees. Space: O(S H T) transient.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.risk.features import brittleness_class

TRUE_GUST_MS = {0: 23.0, 1: 19.0, 2: 15.5}
REF_GUST_MS = 22.0  # gust used to define the true risk class for raters


def storm_weather(rng: np.random.Generator, storm_id: int) -> pd.DataFrame:
    h = np.arange(config.SYNTH_STORM_HOURS)
    peak = rng.uniform(*config.SYNTH_PEAK_GUST_MS)
    width = rng.uniform(2.0, 4.0)
    base = 7.0 + (peak - 7.0) * np.exp(-0.5 * ((h - config.SYNTH_STORM_PEAK_HOUR) / width) ** 2)
    gust = np.maximum(0.0, base + rng.normal(0, 1.0, len(h)))
    rain = np.maximum(0.0, rng.gamma(2.0, 2.0, len(h)) * (base / peak))
    antecedent = rng.uniform(0, 60)
    return pd.DataFrame({"storm_id": storm_id, "hour": h, "gust_ms": gust,
                         "wind_ms": gust * 0.6, "rain_mm": rain,
                         "rain72_mm": antecedent + np.cumsum(rain)})


def true_logit(gust: np.ndarray, rain72: np.ndarray, cls: np.ndarray, exposure: np.ndarray,
               defect: np.ndarray) -> np.ndarray:
    g = np.vectorize(TRUE_GUST_MS.get)(cls)
    return -9.5 + 0.25 * (gust * (1 + 0.25 * exposure) - g) + 0.03 * rain72 + 1.4 * defect


def generate(trees: pd.DataFrame, seed: int = config.SYNTH_SEED):
    """(weather, falls, latent, ratings, true_class, rater_confusion), all synthetic."""
    rng = np.random.default_rng(seed)
    n = len(trees)
    cls = brittleness_class(trees["species_clean"])
    latent = pd.DataFrame({"tree_id": trees["tree_id"].to_numpy(),
                           "synth_exposure": rng.normal(0, 1, n),
                           "synth_defect": rng.binomial(1, 0.08, n).astype(float)})
    weather, falls = [], []
    for s in range(config.SYNTH_N_STORMS):
        w = storm_weather(rng, s)
        weather.append(w)
        alive = np.ones(n, dtype=bool)
        for row in w.itertuples():
            z = true_logit(np.full(n, row.gust_ms), np.full(n, row.rain72_mm), cls,
                           latent["synth_exposure"].to_numpy(), latent["synth_defect"].to_numpy())
            fell = alive & (rng.random(n) < 1 / (1 + np.exp(-z)))
            falls += [{"storm_id": s, "tree_id": int(t), "hour": int(row.hour)}
                      for t in trees["tree_id"].to_numpy()[fell]]
            alive &= ~fell
    ref = true_logit(np.full(n, REF_GUST_MS), np.full(n, 40.0), cls,
                     latent["synth_exposure"].to_numpy(), latent["synth_defect"].to_numpy())
    true_class = 1 + np.searchsorted(np.quantile(ref, [0.25, 0.5, 0.75]), ref)
    truth = pd.DataFrame({"tree_id": trees["tree_id"].to_numpy(), "synth_true_class": true_class})
    ratings, conf = simulate_ratings(rng, truth)
    r, a, b = np.meshgrid(*[np.arange(s) for s in conf.shape], indexing="ij")
    confusion = pd.DataFrame({"rater_id": r.ravel(), "true_class": a.ravel() + 1,
                              "label": b.ravel() + 1, "synth_prob": conf.ravel()})
    return (pd.concat(weather, ignore_index=True),
            pd.DataFrame(falls, columns=["storm_id", "tree_id", "hour"]), latent, ratings,
            truth, confusion)


def rater_confusions(rng: np.random.Generator, n_raters: int, k: int) -> np.ndarray:
    """(R, K, K) row-stochastic matrices: diagonal 0.5-0.9, the rest mostly to neighbours."""
    out = np.zeros((n_raters, k, k))
    for r in range(n_raters):
        acc = rng.uniform(0.5, 0.9)
        for c in range(k):
            off = np.array([1.0 / (1 + abs(c - j)) ** 2 if j != c else 0.0 for j in range(k)])
            out[r, c] = (1 - acc) * off / off.sum()
            out[r, c, c] = acc
    return out


def simulate_ratings(rng: np.random.Generator, truth: pd.DataFrame,
                     confusion: np.ndarray | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Each rated tree gets 3 of the raters; label drawn from that rater's confusion row.
    Returns (ratings, confusion matrices used)."""
    k = config.N_RISK_CLASSES
    conf = rater_confusions(rng, config.SYNTH_N_RATERS, k) if confusion is None else confusion
    m = min(config.SYNTH_RATED_TREES, len(truth))
    picks = rng.choice(len(truth), m, replace=False)
    rows = []
    for i in picks:
        c = int(truth["synth_true_class"].iloc[i]) - 1
        for r in rng.choice(len(conf), min(3, len(conf)), replace=False):
            rows.append({"tree_id": int(truth["tree_id"].iloc[i]), "rater_id": int(r),
                         "label": int(rng.choice(k, p=conf[r, c])) + 1})
    return pd.DataFrame(rows, columns=["tree_id", "rater_id", "label"]), conf


def main() -> int:
    p = config.DATA_PROCESSED
    try:
        trees = pd.read_parquet(p / "trees.parquet")
    except FileNotFoundError:
        print("run `make data` first", file=sys.stderr)
        return 1
    weather, falls, latent, ratings, truth, conf = generate(trees)
    for name, df in (("synth_storm_weather", weather), ("synth_falls", falls),
                     ("synth_tree_latent", latent), ("synth_ratings", ratings),
                     ("synth_true_class", truth), ("synth_rater_confusion", conf)):
        df.to_parquet(p / f"{name}.parquet", index=False)
    per = falls.groupby("storm_id").size().reindex(range(config.SYNTH_N_STORMS), fill_value=0)
    print(f"wrote SYNTHETIC storms: {config.SYNTH_N_STORMS} storms, falls per storm "
          f"{per.tolist()}, {len(ratings)} ratings of {ratings['tree_id'].nunique()} trees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
