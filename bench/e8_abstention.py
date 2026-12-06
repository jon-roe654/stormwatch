"""E8: abstention - conformal coverage, risk-coverage curve, model vs rater agreement.

On SYNTHETIC storms and ratings (SPEC 8, E8):
  * split-conformal over {low, high} storm-level risk, tested leave-one-storm-out with five
    calibrations (next storm marginal / pooled marginal / pooled Mondrian / Mondrian within
    the storm's gust tercile / weighted Mondrian for covariate shift): coverage overall
    and on the trees that fell (recall of the screen), share of trees screened in, and the
    abstention (empty-set) rate;
  * risk-coverage: selective Brier score when only the most confident trees are kept;
  * agreement: Krippendorff's alpha rater-vs-rater (the human ceiling) vs model-vs-raters
    (model storm risk binned into 4 classes) vs Dawid-Skene consensus-vs-raters.
Writes bench/results/e8_abstention.csv, e8_abstention_curve.csv and
report/figures/e8_abstention.png.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.risk.abstain import SplitConformal
from stormwatch.risk.conformal_variants import gust_tercile, severity_sets, weighted_sets
from stormwatch.risk.dawid_skene import dawid_skene, krippendorff_alpha
from stormwatch.risk.metrics import brier
from stormwatch.risk.pipeline import labelled_rows, load_synthetic, loso_predictions, storm_level

NAME = "e8_abstention"


VARIANTS = ["next storm, marginal", "pooled LOSO, marginal", "pooled LOSO, Mondrian (ours)",
            "Mondrian by gust tercile", "weighted Mondrian (shift)"]


def conformal_rows(sl: pd.DataFrame, peak_gust: pd.Series) -> list[dict]:
    """Per held-out storm, five calibrations: the old one (the next storm, marginal),
    pooled other storms (marginal / Mondrian), Mondrian within the storm's gust tercile,
    and weighted Mondrian for covariate shift (risk/conformal_variants.py)."""
    storms = sorted(sl["storm_id"].unique())
    out = []
    for k, s in enumerate(storms):
        test = sl[sl["storm_id"] == s]
        nxt = sl[sl["storm_id"] == storms[(k + 1) % len(storms)]]
        pooled = sl[sl["storm_id"] != s]
        cal_gust = peak_gust.reindex(pooled["storm_id"]).to_numpy()
        edges = np.quantile(peak_gust.drop(s).to_numpy(), [1 / 3, 2 / 3])
        p_t, y_t = test["p_storm"].to_numpy(), test["fell"].to_numpy().astype(bool)
        for name, cal, mond in (("next storm, marginal", nxt, False),
                                ("pooled LOSO, marginal", pooled, False),
                                ("pooled LOSO, Mondrian (ours)", pooled, True),
                                (VARIANTS[3], pooled, None), (VARIANTS[4], pooled, None)):
            if mond is not None:
                sc = SplitConformal(mondrian=mond).fit(cal["p_storm"], cal["fell"])
                sets, ql, qh = sc.sets(p_t), sc.q_low, sc.q_high
            elif name == VARIANTS[3]:
                sets = severity_sets(cal["p_storm"].to_numpy(), cal["fell"].to_numpy(),
                                     gust_tercile(cal_gust, edges), p_t,
                                     int(gust_tercile([peak_gust[s]], edges)[0]))
                ql = qh = np.nan
            else:
                sets = weighted_sets(cal["p_storm"].to_numpy(), cal["fell"].to_numpy(), p_t)
                ql = qh = np.nan
            hit = np.where(y_t, sets[:, 1], sets[:, 0])
            out.append({"test_storm": int(s), "variant": name, "alpha": config.ALPHA,
                        "q_low": ql, "q_high": qh,
                        "coverage": float(hit.mean()),
                        "coverage_falls": float(hit[y_t].mean()) if y_t.any() else np.nan,
                        "coverage_no_fall": float(hit[~y_t].mean()),
                        "both_rate": float((sets[:, 0] & sets[:, 1]).mean()),
                        "empty_rate": float((~sets[:, 0] & ~sets[:, 1]).mean()),
                        "abstain_rate": float((~sets[:, 0] & ~sets[:, 1]).mean()),
                        "screened_in_rate": float(sets[:, 1].mean()),
                        "falls_screened_in": float(sets[:, 1][
                            test["fell"].to_numpy().astype(bool)].mean()),
                        "fall_rate": float(test["fell"].mean())})
    return out


def risk_coverage(sl: pd.DataFrame) -> pd.DataFrame:
    conf = np.abs(sl["p_storm"] - config.HIGH_RISK_P)  # far from the decision line = confident
    order = np.argsort(-conf.to_numpy())
    p, y = sl["p_storm"].to_numpy()[order], sl["fell"].to_numpy()[order]
    rows = []
    for cov in np.linspace(0.1, 1.0, 10):
        k = max(1, int(cov * len(p)))
        rows.append({"coverage": cov, "selective_brier": brier(p[:k], y[:k]),
                     "high_risk_share": float((p[:k] >= config.HIGH_RISK_P).mean())})
    return pd.DataFrame(rows)


def agreement(sl: pd.DataFrame, ratings: pd.DataFrame) -> list[dict]:
    mean_p = sl.groupby("tree_id")["p_storm"].mean()
    rated = mean_p.reindex(ratings["tree_id"].unique()).dropna()
    model_cls = 1 + np.searchsorted(np.quantile(rated, [0.25, 0.5, 0.75]), rated.to_numpy())
    model = pd.DataFrame({"tree_id": rated.index, "rater_id": -1, "label": model_cls})
    ds = dawid_skene(ratings)
    cons = pd.DataFrame({"tree_id": ds.tree_ids, "rater_id": -2,
                         "label": ds.posterior.argmax(1) + 1})
    out = [{"comparison": "rater vs rater (human ceiling)",
            "alpha_ordinal": krippendorff_alpha(ratings)}]
    for name, extra in (("model vs raters", model), ("Dawid-Skene consensus vs raters", cons)):
        pairs = []
        for r in sorted(ratings["rater_id"].unique()):
            mine = ratings[ratings["rater_id"] == r]
            both = pd.concat([mine, extra[extra["tree_id"].isin(mine["tree_id"])]])
            pairs.append(krippendorff_alpha(both))
        out.append({"comparison": name, "alpha_ordinal": float(np.mean(pairs))})
    out.append({"comparison": "trees over DS entropy tau (abstain: RATERS)",
                "alpha_ordinal": float((ds.entropy() > config.DS_ENTROPY_TAU).mean())})
    return out


def main() -> int:
    try:
        trees, weather, falls = load_synthetic()
        ratings = pd.read_parquet(config.DATA_PROCESSED / "synth_ratings.parquet")
    except FileNotFoundError:
        print("run `make data` and `make storms` first", file=sys.stderr)
        return 1
    sl = storm_level(loso_predictions(labelled_rows(trees, weather, falls)))
    conf = pd.DataFrame(conformal_rows(sl, weather.groupby("storm_id")["gust_ms"].max()))
    agree = pd.DataFrame(agreement(sl, ratings))
    curve = risk_coverage(sl)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([conf.assign(section="conformal"), agree.assign(section="agreement")]).to_csv(
        config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    curve.to_csv(config.BENCH_RESULTS / f"{NAME}_curve.csv", index=False)
    print(conf.round(4).to_string(index=False))
    print(agree.round(3).to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    piv = conf.pivot_table(index="variant", values=["coverage", "coverage_falls",
                                                    "screened_in_rate"], aggfunc="mean")
    order = VARIANTS
    piv = piv.reindex(order)
    x = np.arange(len(piv))
    a1.bar(x - 0.27, piv["coverage"], 0.27, label="coverage (all trees)")
    a1.bar(x, piv["coverage_falls"], 0.27, label="falls caught by screen (recall)")
    a1.bar(x + 0.27, piv["screened_in_rate"], 0.27, label="share of trees screened in")
    a1.axhline(1 - config.ALPHA, color="k", ls="--", label=f"target 1 - alpha = {1 - config.ALPHA}")
    a1.set_xticks(x, [o.replace(", ", "\n") for o in order], fontsize=8)
    a1.set_ylim(0, 1.05)
    a1.set_title(f"Split conformal, mean over {conf['test_storm'].nunique()} held-out "
                 "storms (SYNTHETIC)")
    a1.legend(fontsize=7, loc="lower left")
    a2.plot(curve["coverage"], curve["selective_brier"], "o-")
    a2.set_xlabel("coverage (share of trees kept, most confident first)")
    a2.set_ylabel("Brier score on kept trees")
    a2.set_title("Risk-coverage curve")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv, {NAME}_curve.csv, report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
