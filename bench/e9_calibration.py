"""E9: calibration of the fall model, leave-one-storm-out and leave-one-zone-out (SPEC 8).

Prior vs LightGBM vs LightGBM + isotonic on SYNTHETIC storms: AUROC, Brier, ECE per held-out
storm and per held-out spatial zone, plus a pooled reliability diagram.
Writes bench/results/e9_calibration.csv and report/figures/e9_calibration.png.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from stormwatch import config
from stormwatch.risk.fall_model import Calibrated, GBMFallModel, PhysicsPrior
from stormwatch.risk.metrics import auroc, brier, ece, reliability
from stormwatch.risk.pipeline import (
    MODELS,
    labelled_rows,
    load_synthetic,
    loso_predictions,
    zone_of,
)

NAME = "e9_calibration"


def scores(df: pd.DataFrame, split: str, held_out) -> list[dict]:
    return [{"split": split, "held_out": held_out, "model": m, "n_rows": len(df),
             "n_falls": int(df["fell"].sum()), "auroc": auroc(df[f"p_{m}"], df["fell"]),
             "brier": brier(df[f"p_{m}"], df["fell"]), "ece": ece(df[f"p_{m}"], df["fell"])}
            for m in MODELS]


def lozo(rows: pd.DataFrame, zones: pd.Series) -> list[dict]:
    """Leave-one-zone-out: train on other zones (all storms), calibrate on 20% of them."""
    rows = rows.assign(zone=zones.reindex(rows["tree_id"]).to_numpy())
    out = []
    for z in sorted(rows["zone"].unique()):
        rest, test = rows[rows["zone"] != z], rows[rows["zone"] == z].copy()
        cal_trees = rest["tree_id"].drop_duplicates().sample(frac=0.2, random_state=0)
        cal = rest[rest["tree_id"].isin(cal_trees)]
        gbm = GBMFallModel().fit(rest[~rest["tree_id"].isin(cal_trees)])
        iso = Calibrated(gbm).fit(cal, cal["fell"])
        test["p_prior"] = PhysicsPrior().predict_proba(test)
        test["p_gbm"] = gbm.predict_proba(test)
        test["p_gbm_isotonic"] = iso.predict_proba(test)
        out += scores(test, "leave-one-zone-out", int(z))
    return out


def main() -> int:
    try:
        trees, weather, falls = load_synthetic()
    except FileNotFoundError:
        print("run `make data` and `make storms` first", file=sys.stderr)
        return 1
    rows = labelled_rows(trees, weather, falls)
    pred = loso_predictions(rows)
    res = []
    for s, g in pred.groupby("storm_id"):
        res += scores(g, "leave-one-storm-out", int(s))
    res += lozo(rows, zone_of(trees))
    df = pd.DataFrame(res)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    summ = df.groupby(["split", "model"])[["auroc", "brier", "ece"]].mean()
    print(summ.round(5).to_string())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    hi = max(0.05, float(pred[[f"p_{m}" for m in MODELS]].quantile(0.999).max()))
    for m in MODELS:
        r = reliability(pred[f"p_{m}"] / hi, pred["fell"] / 1.0)  # zoom: rescale to [0, hi]
        r = r[r["n"] > 0]
        a1.plot(r["mean_p"] * hi, r["freq"], "o-", label=m)
    a1.plot([0, hi], [0, hi], "k:", lw=1, label="perfect")
    a1.set_xlabel("predicted hourly fall probability")
    a1.set_ylabel("observed fall frequency")
    a1.set_title("Reliability, pooled leave-one-storm-out (SYNTHETIC storms)")
    a1.legend()
    s = df[df["split"] == "leave-one-storm-out"].pivot(index="held_out", columns="model",
                                                        values="ece")
    s[list(MODELS)].plot.bar(ax=a2, rot=0)
    a2.set_xlabel("held-out storm")
    a2.set_ylabel("ECE (lower is better)")
    a2.set_yscale("log")
    a2.set_title("Expected calibration error per held-out storm")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
