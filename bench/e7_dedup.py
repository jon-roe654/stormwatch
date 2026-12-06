"""E7: de-duplication quality on SYNTHETIC complaint clusters with known truth (SPEC 8).

Pairwise precision / recall of the merged clusters against synth_incident_id, LSH
candidate-pair reduction vs all N(N-1)/2 pairs, LSH recall of true duplicate pairs, and an
ablation without the "same tree or within 30 m" test (text similarity alone).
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
from stormwatch.strings.dedup import dedup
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
    tree_ids, xy, streets = [], [], []
    for c in comp.itertuples():
        gps = (c.gps_lon, c.gps_lat) if np.isfinite(c.gps_lon) else None
        r = resolver.resolve(c.text, gps)
        streets.append(frozenset(r.streets))
        tree_ids.append(r.tree_id if r.tree_id is not None and not r.needs_review else -1)
        if gps is not None:
            gx, gy = to_utm(np.array([gps[0]]), np.array([gps[1]]))
            xy.append((gx[0], gy[0]))
        elif not r.needs_review and r.location is not None:
            xy.append(r.location)  # confident resolution: the matched tree's position
        else:
            xy.append((np.nan, np.nan))  # vague place: location cannot vouch for a merge
    tree_ids, xy = np.array(tree_ids), np.array(xy, dtype=float)
    truth = comp["synth_incident_id"].to_numpy()
    copy = (comp["synth_report_no"].eq(0) | comp["synth_is_forward"]).to_numpy()
    texts = comp["text"].tolist()
    n = len(texts)

    t0 = time.perf_counter()
    full = dedup(texts, tree_ids, xy, streets=streets)
    t_dedup = time.perf_counter() - t0
    spec_only = dedup(texts, tree_ids, xy)  # SPEC rule alone: no fallback without location
    text_only = dedup(texts, np.zeros(n, dtype=int))  # every pair "same tree": text decides
    rows = []
    for name, res in (("lsh + place test + no-location fallback", full),
                      ("lsh + tree/30 m test only", spec_only),
                      ("lsh text only (ablation)", text_only)):
        rows.append({"method": name, "n": n, **pair_scores(res.labels, truth, copy),
                     "clusters": int(res.labels.max() + 1), "true_incidents": len(set(truth)),
                     "candidate_pairs": res.n_candidate_pairs, "all_pairs": n * (n - 1) // 2,
                     "candidate_fraction": res.n_candidate_pairs / (n * (n - 1) / 2),
                     "merged_pairs": res.n_merged_pairs, "seconds": t_dedup})
    # LSH S-curve: empirical candidate rate vs exact Jaccard, and recall of true dup pairs.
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
    dups = curve[curve["true_duplicate"]]
    for r in rows:
        r["lsh_recall_of_true_pairs"] = float(dups["candidate"].mean()) if len(dups) else np.nan
    out = pd.DataFrame(rows)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    agg.drop(columns="bin").to_csv(config.BENCH_RESULTS / f"{NAME}_curve.csv", index=False)
    print(out.drop(columns=["all_pairs"]).round(4).to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(agg["jaccard_mid"], agg["candidate_rate"], "o", label="empirical (LSH 32 x 4)")
    jj = np.linspace(0, 1, 200)
    a1.plot(jj, [candidate_probability(j) for j in jj], "-", label="theory 1-(1-J^4)^32")
    a1.plot(agg["jaccard_mid"], agg["dup_rate"], "x--", label="share that are true duplicates")
    a1.axvline(config.DEDUP_JACCARD, color="0.6", ls=":", label="merge threshold")
    a1.set_xlabel("exact Jaccard of 5-char shingles")
    a1.set_ylabel("fraction of pairs")
    a1.set_title("LSH candidate S-curve (synthetic complaints)")
    a1.legend(fontsize=8)
    x = np.arange(len(out))
    a2.bar(x - 0.2, out["pair_precision"], 0.4, label="pairwise precision")
    a2.bar(x + 0.2, out["pair_recall"], 0.4, label="pairwise recall")
    a2.set_xticks(x, out["method"])
    a2.set_ylim(0, 1)
    a2.set_title(f"Dedup vs truth: {n} complaints, {len(set(truth))} incidents")
    a2.legend()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv, {NAME}_curve.csv, report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
