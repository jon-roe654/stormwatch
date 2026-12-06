"""Fall model, metrics, Dawid-Skene, Krippendorff's alpha and abstention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import roc_auc_score

from stormwatch import config
from stormwatch.io.synth_storms import rater_confusions, simulate_ratings
from stormwatch.risk.abstain import SplitConformal, abstain
from stormwatch.risk.dawid_skene import dawid_skene, krippendorff_alpha
from stormwatch.risk.fall_model import (
    Calibrated,
    GBMFallModel,
    PhysicsPrior,
    case_control,
    storm_probability,
)
from stormwatch.risk.features import (
    brittleness_class,
    hourly_features,
    label_falls,
    static_features,
)
from stormwatch.risk.metrics import auroc, brier, ece, reliability


def toy_trees(n=50):
    return pd.DataFrame({"tree_id": np.arange(n), "species_clean": ["Delonix regia"] * n,
                         "height_m": np.nan, "snap_dist_m": 5.0, "dq_flag": False})


def toy_weather(hours=6, storm=0, gust=20.0):
    return pd.DataFrame({"storm_id": storm, "hour": np.arange(hours), "gust_ms": gust,
                         "wind_ms": gust * 0.6, "rain_mm": 1.0, "rain72_mm": 30.0})


def test_features_and_labels():
    assert brittleness_class(pd.Series(["Delonix regia", "Azadirachta indica", "Nope"])).tolist() \
        == [2, 0, 1]
    st_ = static_features(toy_trees(3))
    assert (st_["g_species"] == config.BRITTLENESS_GUST_MS[2]).all()
    rows = hourly_features(st_, toy_weather(4))
    assert len(rows) == 12 and (rows["cluster_signal"] == 0).all()
    lab = label_falls(rows, pd.DataFrame({"storm_id": [0], "tree_id": [1], "hour": [2]}))
    t1 = lab[lab["tree_id"] == 1]
    assert t1["hour"].tolist() == [0, 1, 2] and t1["fell"].tolist() == [0, 0, 1]
    assert lab["fell"].sum() == 1 and len(lab) == 11


def test_prior_monotone_and_storm_probability():
    X = pd.DataFrame({"gust_excess": [-5.0, 0.0, 5.0], "rain72_mm": [10.0, 10.0, 10.0]})
    p = PhysicsPrior().predict_proba(X)
    assert np.all(np.diff(p) > 0) and np.all((p > 0) & (p < 1))
    rows = pd.DataFrame({"tree_id": [1, 1, 2], "hour": [0, 1, 0]})
    sp = storm_probability(rows, np.array([0.5, 0.5, 0.1]))
    assert sp[1] == pytest.approx(0.75) and sp[2] == pytest.approx(0.1)
    assert storm_probability(rows, np.array([0.5, 0.5, 0.1]), until_hour=0)[1] == pytest.approx(0.5)


def synthetic_rows(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    st_ = static_features(toy_trees(n))
    df = st_.assign(storm_id=0, hour=0, gust_ms=rng.uniform(5, 35, n), rain_mm=1.0,
                    rain72_mm=rng.uniform(0, 80, n))
    df["wind_ms"] = df["gust_ms"] * 0.6
    df["gust_excess"] = df["gust_ms"] - df["g_species"]
    df["cluster_signal"] = df["hazard_flag"] = 0.0
    p = 1 / (1 + np.exp(-(-5 + 0.3 * df["gust_excess"])))
    df["fell"] = (rng.random(n) < p).astype(int)
    return df, p


def test_gbm_monotone_in_gust_and_calibration():
    df, _ = synthetic_rows()
    m = GBMFallModel().fit(df)
    grid = df.head(1).loc[np.zeros(30, int)].reset_index(drop=True)
    grid["gust_ms"] = np.linspace(5, 35, 30)
    grid["wind_ms"] = grid["gust_ms"] * 0.6
    grid["gust_excess"] = grid["gust_ms"] - grid["g_species"]
    assert np.all(np.diff(m.predict_proba(grid)) >= -1e-12)
    test, _ = synthetic_rows(seed=1)
    cal = Calibrated(m).fit(df, df["fell"])
    assert auroc(cal.predict_proba(test), test["fell"]) > 0.8
    assert ece(cal.predict_proba(test), test["fell"]) < 0.05


def test_case_control_ratio():
    df = pd.DataFrame({"fell": [1] * 5 + [0] * 1000})
    s, frac = case_control(df, ratio=20)
    assert s["fell"].sum() == 5 and (s["fell"] == 0).sum() == 100 and frac == pytest.approx(0.1)


@settings(max_examples=50)
@given(st.lists(st.tuples(st.floats(0, 1), st.booleans()), min_size=2, max_size=60))
def test_auroc_matches_sklearn(pairs):
    p = np.array([a for a, _ in pairs])
    y = np.array([b for _, b in pairs])
    if y.all() or not y.any():
        assert np.isnan(auroc(p, y))
    else:
        assert auroc(p, y) == pytest.approx(roc_auc_score(y, p))


def test_brier_and_ece():
    y = np.array([0, 1, 0, 1])
    assert brier(np.array([0, 1, 0, 1.0]), y) == 0.0
    assert brier(np.full(4, 0.5), y) == pytest.approx(0.25)
    assert ece(np.full(4, 0.5), y) == pytest.approx(0.0)
    assert ece(np.full(4, 0.9), y) == pytest.approx(0.4)
    r = reliability(np.array([0.05, 0.95]), np.array([0, 1]))
    assert r["n"].sum() == 2 and len(r) == config.N_CALIBRATION_BINS


def test_dawid_skene_recovers_simulated_raters():
    rng = np.random.default_rng(3)
    k, n = config.N_RISK_CLASSES, 10000  # ~1,500 ratings per confusion row: SE ~0.012
    truth = pd.DataFrame({"tree_id": np.arange(n), "synth_true_class": rng.integers(1, k + 1, n)})
    conf = rater_confusions(rng, 5, k)
    old = config.SYNTH_RATED_TREES
    config.SYNTH_RATED_TREES = n
    try:
        ratings, _ = simulate_ratings(rng, truth, conf)
    finally:
        config.SYNTH_RATED_TREES = old
    res = dawid_skene(ratings)
    assert np.abs(res.confusion - conf[res.rater_ids]).max() < 0.05
    acc = (res.posterior.argmax(1) + 1 ==
           truth.set_index("tree_id").loc[res.tree_ids, "synth_true_class"].to_numpy()).mean()
    assert acc > 0.8
    assert np.allclose(res.posterior.sum(1), 1) and res.reliability().shape == (5,)


def test_krippendorff_alpha():
    same = pd.DataFrame({"tree_id": [1, 1, 2, 2, 3, 3], "rater_id": [0, 1] * 3,
                         "label": [1, 1, 3, 3, 4, 4]})
    for metric in ("nominal", "ordinal", "interval"):
        assert krippendorff_alpha(same, metric) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    rand = pd.DataFrame({"tree_id": np.repeat(np.arange(2000), 2), "rater_id": [0, 1] * 2000,
                         "label": rng.integers(1, 5, 4000)})
    assert abs(krippendorff_alpha(rand, "nominal")) < 0.05
    # textbook example: 2 coders, nominal, values (a,a),(a,b),(b,b),(b,b) -> alpha = 8/15
    ex = pd.DataFrame({"tree_id": [1, 1, 2, 2, 3, 3, 4, 4], "rater_id": [0, 1] * 4,
                       "label": [1, 1, 1, 2, 2, 2, 2, 2]})
    assert krippendorff_alpha(ex, "nominal") == pytest.approx(1 - (2 / 8) / ((2 * 3 * 5) / (8 * 7)))
    with pytest.raises(ValueError):
        krippendorff_alpha(ex, "cosine")


def test_split_conformal_coverage():
    rng = np.random.default_rng(1)
    covs = []
    for _ in range(40):
        p = rng.uniform(0, 1, 400)
        y = rng.random(400) < p
        sc = SplitConformal(0.1, mondrian=False).fit(p[:200], y[:200])
        covs.append(sc.coverage(p[200:], y[200:]))
    assert np.mean(covs) >= 0.9 - 0.01
    sets = sc.sets(np.array([0.0, 0.5, 1.0]))
    assert sets[0, 0] and sets[2, 1]
    with pytest.raises(ValueError):
        SplitConformal(1.5)


def test_mondrian_conformal_covers_the_rare_class():
    rng = np.random.default_rng(2)
    marg, mond = [], []
    for _ in range(40):
        p = rng.beta(0.3, 6.0, 2000)  # rare positives, like tree falls
        y = rng.random(2000) < p
        a = SplitConformal(0.1, mondrian=False).fit(p[:1000], y[:1000])
        b = SplitConformal(0.1).fit(p[:1000], y[:1000])
        marg.append(a.coverage(p[1000:], y[1000:], cls=True))
        mond.append(b.coverage(p[1000:], y[1000:], cls=True))
    assert np.mean(mond) >= 0.9 - 0.02  # class-conditional guarantee on positives
    assert np.mean(marg) < np.mean(mond)  # marginal conformal under-covers positives


def test_abstain_reason_priority():
    ids = np.array([1, 2, 3, 4])
    sets = np.array([[False, False], [True, False], [True, False], [True, True]])
    out = abstain(ids, sets, ds_entropy=pd.Series({1: 2.0, 2: 2.0}),
                  resolver_review=pd.Series({3: True}), dq_flag=pd.Series({3: True, 4: True}))
    assert out["reason"].tolist() == ["CONFORMAL", "RATERS", "RESOLVER", "DATA"]
    assert out["screened_in"].tolist() == [False, False, False, True]
    assert out["abstain"].all()
    none = abstain(ids, sets[[1, 1, 1, 1]])
    assert not none["abstain"].any()
    empty = abstain(ids[:1], np.array([[False, False]]))
    assert empty["reason"].tolist() == ["CONFORMAL"]
