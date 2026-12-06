"""E7: de-duplication quality on SYNTHETIC complaint clusters with known truth (SPEC 8).

The two merge thresholds of the posterior-overlap rule (Bhattacharyya overlap, text
Jaccard) are tuned per density band on E7_TUNE_SEEDS (written to e7_dedup_thresholds.csv)
and evaluated on E7_SEEDS disjoint test seeds at each density in E7_DENSITIES: a real storm gives roughly 1 incident per km^2
(171 fallen trees + 690 branches over 741 km^2 in six days, Deccan Herald), while the
default synthetic file packs ~660 per km^2 into the 0.76 km^2 dev ward.

Methods: ours (posterior overlap + text, density-tuned), the SPEC rule (text + same
resolved tree or within 30 m) and text only (LSH, no location). Pairwise precision /
recall / F1 against synth_incident_id, LSH candidate-pair reduction vs all N(N-1)/2
pairs, and LSH recall of true duplicate pairs.
Writes bench/results/e7_dedup.csv, bench/results/e7_dedup_curve.csv and
report/figures/e7_dedup.png.
"""

from __future__ import annotations

import sys
import time
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.io.synth_complaints import generate
from stormwatch.strings.dedup import dedup, dedup_posterior
from stormwatch.strings.gazetteer import build_gazetteer
from stormwatch.strings.minhash_lsh import MinHasher, candidate_probability, jaccard, lsh_candidates
from stormwatch.strings.normalise import normalise
from stormwatch.strings.rabin_karp import shingles
from stormwatch.strings.resolver import Resolver

NAME = "e7_dedup"


def pair_scores(labels: np.ndarray, truth: np.ndarray, copy: np.ndarray) -> dict[str, float]:
    """Pairwise precision / recall against true incident ids; recall split into pairs of
    copies (both are the first report or forwards of it) and pairs involving a rewrite."""
    pred = {(i, j) for i, j in combinations(range(len(labels)), 2) if labels[i] == labels[j]}
    true = {(i, j) for i, j in combinations(range(len(truth)), 2) if truth[i] == truth[j]}
    tp = pred & true
    cp = {(i, j) for i, j in true if copy[i] and copy[j]}
    rw = true - cp

    def rate(num: set, den: set) -> float:
        return len(num) / len(den) if den else float("nan")

    return {"pair_precision": rate(tp, pred) if pred else 1.0, "pair_recall": rate(tp, true),
            "recall_copy_pairs": rate(tp & cp, cp), "recall_rewrite_pairs": rate(tp & rw, rw),
            "n_copy_pairs": len(cp), "n_rewrite_pairs": len(rw)}


def resolve_all(resolver: Resolver, comp: pd.DataFrame):
    """Resolver outputs needed by both dedup rules."""
    tree_ids, xy, streets, posts, locs = [], [], [], [], []
    for c in comp.itertuples():
        gps = (c.gps_lon, c.gps_lat) if np.isfinite(c.gps_lon) else None
        r = resolver.resolve(c.text, gps)
        streets.append(frozenset(r.streets))
        posts.append(r.posterior)
        locs.append(r.location if r.location is not None else (np.nan, np.nan))
        tree_ids.append(r.tree_id if r.tree_id is not None and not r.needs_review else -1)
        if gps is not None:
            gx, gy = to_utm(np.array([gps[0]]), np.array([gps[1]]))
            xy.append((gx[0], gy[0]))
        elif not r.needs_review and r.location is not None:
            xy.append(r.location)
        else:
            xy.append((np.nan, np.nan))
    return (np.array(tree_ids), np.array(xy, dtype=float), streets, posts,
            np.array(locs, dtype=float))


def area_km2(trees: pd.DataFrame) -> float:
    x, y = to_utm(trees["lon"].to_numpy(), trees["lat"].to_numpy())
    return float((x.max() - x.min()) * (y.max() - y.min()) / 1e6)


def run_methods(resolver, trees, edges, n_inc: int, seed: int,
                bc: float = config.DEDUP_BC, jl: float = config.DEDUP_JACCARD_LOC):
    comp = generate(trees, edges, n_inc, seed=seed)
    tree_ids, xy, streets, posts, locs = resolve_all(resolver, comp)
    texts = comp["text"].tolist()
    truth = comp["synth_incident_id"].to_numpy()
    copy = (comp["synth_report_no"].eq(0) | comp["synth_is_forward"]).to_numpy()
    out = {"ours: posterior overlap + text (density-tuned)": dedup_posterior(texts, posts, locs, bc_min=bc,
                                                             j_min=jl),
           "SPEC rule: text + same tree/30 m": dedup(texts, tree_ids, xy, streets=streets),
           "text only (LSH)": dedup(texts, np.zeros(len(texts), dtype=int))}
    return {k: pair_scores(v.labels, truth, copy) | {"clusters": int(v.labels.max() + 1),
                                                    "true_incidents": len(set(truth)),
                                                    "n": len(texts)}
            for k, v in out.items()}


def f1(d: dict) -> float:
    p, r = d["pair_precision"], d["pair_recall"]
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def main() -> int:
    p = config.DATA_PROCESSED
    try:
        comp = pd.read_parquet(p / "synth_complaints.parquet")
        edges, trees = pd.read_parquet(p / "edges.parquet"), pd.read_parquet(p / "trees.parquet")
        pois, wards = pd.read_parquet(p / "pois.parquet"), pd.read_parquet(p / "wards.parquet")
    except FileNotFoundError as exc:
        print(f"missing input ({exc.filename}); run `make data` and `make complaints`",
              file=sys.stderr)
        return 1
    resolver = Resolver(build_gazetteer(edges, pois, wards["ward"].tolist()), trees, edges)
    area = area_km2(trees)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)

    # 1) Tune the two merge thresholds per density band on separate seeds (never test seeds).
    tuned = {}
    for dens in config.E7_DENSITIES:
        n_inc = max(2, round(dens * area))
        runs = []
        for ts in config.E7_TUNE_SEEDS:
            tcomp = generate(trees, edges, n_inc, seed=ts)
            _, _, _, tposts, tlocs = resolve_all(resolver, tcomp)
            runs.append((tcomp["text"].tolist(), tposts, tlocs,
                         tcomp["synth_incident_id"].to_numpy()))
        grid = []
        for bc in config.E7_GRID_BC:
            for jl in config.E7_GRID_J:
                sc = [f1(pair_scores(dedup_posterior(t, po, lo, bc_min=bc, j_min=jl).labels,
                                     tr, np.ones(len(tr), dtype=bool))) for t, po, lo, tr in runs]
                grid.append((float(np.mean(sc)), bc, jl))
        best = max(grid)
        tuned[dens] = (best[1], best[2])
        print(f"density {dens:>5}/km2: tuned BC >= {best[1]}, Jaccard >= {best[2]} "
              f"(tuning F1 {best[0]:.3f})")
    pd.DataFrame([{"density_per_km2": d, "bc": v[0], "jaccard": v[1]} for d, v in tuned.items()]
                 ).to_csv(config.BENCH_RESULTS / f"{NAME}_thresholds.csv", index=False)

    # 2) Density sweep on test seeds with the thresholds of that density band.
    rows = []
    t0 = time.perf_counter()
    for dens in config.E7_DENSITIES:
        n_inc = max(2, round(dens * area))
        bc_t, jl_t = tuned[dens]
        for s in range(config.E7_SEEDS):
            for method, m in run_methods(resolver, trees, edges, n_inc, 1000 + s,
                                         bc_t, jl_t).items():
                rows.append({"density_per_km2": dens, "seed": s, "method": method,
                             "f1": f1(m), **m, "tuned_bc": bc_t, "tuned_j": jl_t})
    sweep = pd.DataFrame(rows)
    print(f"density sweep: {time.perf_counter() - t0:.0f} s")

    # 3) LSH S-curve on the full synthetic set.
    texts = comp["text"].tolist()
    truth = comp["synth_incident_id"].to_numpy()
    n = len(texts)
    sets = [shingles(normalise(t)) for t in texts]
    cand = lsh_candidates(MinHasher().signatures(sets))
    js, is_cand, is_dup = [], [], []
    for i, j in combinations(range(n), 2):
        js.append(jaccard(sets[i], sets[j]))
        is_cand.append((i, j) in cand)
        is_dup.append(truth[i] == truth[j])
    curve = pd.DataFrame({"jaccard": js, "candidate": is_cand, "true_duplicate": is_dup})
    bins = np.linspace(0, 1, 21)
    curve["bin"] = pd.cut(curve["jaccard"], bins, include_lowest=True)
    agg = curve.groupby("bin", observed=True).agg(pairs=("candidate", "size"),
                                                  candidate_rate=("candidate", "mean"),
                                                  dup_rate=("true_duplicate", "mean")).reset_index()
    agg["jaccard_mid"] = [b.mid for b in agg["bin"]]
    agg["theory"] = [candidate_probability(j) for j in agg["jaccard_mid"]]
    sweep["lsh_candidate_fraction"] = len(cand) / (n * (n - 1) / 2)
    sweep["lsh_recall_of_true_pairs"] = float(curve.loc[curve["true_duplicate"],
                                                        "candidate"].mean())
    sweep.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    agg.drop(columns="bin").to_csv(config.BENCH_RESULTS / f"{NAME}_curve.csv", index=False)
    summ = sweep.groupby(["density_per_km2", "method"])[
        ["pair_precision", "pair_recall", "f1"]].agg(["mean", ci95])
    print(summ.round(3).to_string())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(agg["jaccard_mid"], agg["candidate_rate"], "o", label="empirical (LSH 32 x 4)")
    jj = np.linspace(0, 1, 200)
    a1.plot(jj, [candidate_probability(j) for j in jj], "-", label="theory 1-(1-J^4)^32")
    a1.plot(agg["jaccard_mid"], agg["dup_rate"], "x--", label="share that are true duplicates")
    a1.set_xlabel("exact Jaccard of 5-char shingles")
    a1.set_ylabel("fraction of pairs")
    a1.set_title("LSH candidate S-curve (synthetic complaints)")
    a1.legend(fontsize=8)
    for method, g in sweep.groupby("method"):
        st = g.groupby("density_per_km2")["f1"].agg(["mean", ci95])
        a2.errorbar(st.index, st["mean"], yerr=st["ci95"], marker="o", capsize=3, label=method)
    a2.axvspan(1, 10, color="0.9", label="realistic storm density (~1-10)")
    a2.set_xscale("log")
    a2.set_ylim(0, 1)
    a2.set_xlabel("incidents per km^2 (synthetic)")
    a2.set_ylabel(f"pairwise F1 (mean +/- 95% CI, {config.E7_SEEDS} seeds)")
    a2.set_title("De-duplication vs incident density")
    a2.legend(fontsize=7)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv, {NAME}_curve.csv, report/figures/{NAME}.png")
    return 0


def ci95(x: pd.Series) -> float:
    """Half-width of a normal-approximation 95% confidence interval of the mean."""
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
