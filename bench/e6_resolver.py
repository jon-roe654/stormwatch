"""E6: resolver accuracy, and Aho-Corasick vs repeated KMP vs gazetteer size (SPEC 8).

Per slice (all / GPS / text only / ...): top-1 and top-3 tree accuracy, hit30 (the
dispatch point lands within RESOLVER_RADIUS_M of the true tree), median error, mean
posterior on the true tree, review rate, hit30 when auto-dispatched, and for text-only
reports an oracle bound (best single dispatch point given the true street set).
Writes bench/results/e6_resolver.csv (the slice table above),
bench/results/e6_resolver_matching.csv (matching time vs gazetteer size) and
report/figures/e6_resolver.png. Complaints are SYNTHETIC (synth_complaints.parquet); the
gazetteer is padded beyond its real size with synth_ random street-like patterns.
"""

from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.strings.aho_corasick import AhoCorasick
from stormwatch.strings.gazetteer import build_gazetteer, common_names
from stormwatch.strings.kmp import kmp_find_all
from stormwatch.strings.normalise import normalise, ordinal
from stormwatch.strings.resolver import Resolver

NAME = "e6_resolver"


def load():
    p = config.DATA_PROCESSED
    edges, trees = pd.read_parquet(p / "edges.parquet"), pd.read_parquet(p / "trees.parquet")
    pois, wards = pd.read_parquet(p / "pois.parquet"), pd.read_parquet(p / "wards.parquet")
    comp = pd.read_parquet(p / "synth_complaints.parquet")
    return edges, trees, build_gazetteer(edges, pois, wards["ward"].tolist()), comp


def oracle(trees: pd.DataFrame, edges: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """Ceiling for a text-only complaint: the set S of trees consistent with everything the
    text reveals (true street, crossing street if named, species if named, 'big' if said).
    A perfect reader still has to guess inside S: top-1 = 1/|S|, and the best dispatch
    point (medoid of S) reaches a fraction of S within RESOLVER_RADIUS_M."""
    x, y = to_utm(trees["lon"].to_numpy(), trees["lat"].to_numpy())
    xy = np.column_stack([x, y])
    name = edges.set_index("edge_id")["name"].fillna("").astype(str).map(normalise)
    street = name.reindex(trees["nearest_edge_id"]).fillna("").to_numpy()
    terms = {t.key: t.points for t in build_gazetteer(edges) if t.kind == "street"}
    common = common_names()
    sp = trees["species_clean"].fillna("").str.lower().map(lambda s: common.get(s, s)).to_numpy()
    girth = pd.to_numeric(trees["girth_cm"], errors="coerce")
    big = (girth > girth.quantile(config.SYNTH_BIG_QUANTILE)).to_numpy()
    pos = {t: i for i, t in enumerate(trees["tree_id"])}
    rows = []
    for c in comp.itertuples():
        i = pos[c.synth_tree_id]
        m = street == street[i]
        if c.synth_has_cross and normalise(c.synth_cross_street) in terms:
            pts = terms[normalise(c.synth_cross_street)]
            d = np.sqrt(((xy[:, None, :] - pts[None, :, :]) ** 2).sum(-1).min(1))
            m &= d <= config.NEAR_STREET_M
        if c.synth_named_species:
            m &= sp == sp[i]
        if c.synth_size_word:
            m &= big
        s = xy[m]
        dist = np.sqrt(((s[:, None, :] - s[None, :, :]) ** 2).sum(-1))
        med = dist.sum(1).argmin()
        rows.append({"oracle_top1": 1.0 / m.sum(),
                     "oracle_hit": float((dist[med] <= config.RESOLVER_RADIUS_M).mean()),
                     "set_size": int(m.sum())})
    return pd.DataFrame(rows, index=comp.index)


def accuracy(resolver: Resolver, comp: pd.DataFrame, orc: pd.DataFrame) -> pd.DataFrame:
    xy = dict(zip(resolver.tree_ids.tolist(), map(tuple, resolver.xy)))
    rows = []
    for c in comp.itertuples():
        gps = (c.gps_lon, c.gps_lat) if np.isfinite(c.gps_lon) else None
        t0 = time.perf_counter()
        res = resolver.resolve(c.text, gps)
        ms = (time.perf_counter() - t0) * 1e3
        ids = [i for i, _ in res.candidates]
        tx, ty = xy[c.synth_tree_id]
        err = np.hypot(res.location[0] - tx, res.location[1] - ty) if res.location else np.inf
        hit = err <= config.RESOLVER_RADIUS_M
        rows.append({"gps": gps is not None, "lang": c.synth_lang, "typos": c.synth_n_typos > 0,
                     "cross": c.synth_has_cross, "top1": bool(ids) and ids[0] == c.synth_tree_id,
                     "top3": c.synth_tree_id in ids, "review": res.needs_review, "ms": ms,
                     "err_m": err, "hit": hit, "auto_hit": (not res.needs_review) and hit,
                     "p_true": res.posterior.get(c.synth_tree_id, 0.0),
                     "conf": res.confidence})
    d = pd.DataFrame(rows, index=comp.index).join(orc)
    slices = {"all": d.index == d.index, "gps": d["gps"], "text only": ~d["gps"],
              "english": d["lang"] == "english", "kanglish": d["lang"] == "kanglish",
              "with typos": d["typos"], "names cross street": d["cross"] & ~d["gps"],
              "street only": ~d["cross"] & ~d["gps"]}
    out = []
    for name, m in slices.items():
        s = d[m]
        auto = (~s["review"]).sum()
        t = s[~s["gps"]]
        out.append({"slice": name, "n": len(s), "top1": s["top1"].mean(), "top3": s["top3"].mean(),
                    "hit30": s["hit"].mean(), "median_err_m": s["err_m"].median(),
                    "p_true_mean": s["p_true"].mean(), "review_rate": s["review"].mean(),
                    "hit30_when_auto": s["auto_hit"].sum() / auto if auto else np.nan,
                    "oracle_top1_text": t["oracle_top1"].mean() if len(t) else np.nan,
                    "oracle_hit30_text": t["oracle_hit"].mean() if len(t) else np.nan,
                    "median_ms": s["ms"].median()})
    return pd.DataFrame(out)


def padded_patterns(real: list[str], size: int, rng: np.random.Generator) -> list[str]:
    """Real gazetteer terms plus synth_ street-like names up to `size` patterns."""
    words = sorted({w for t in real for w in t.split() if w.isalpha() and len(w) > 3})
    pats = list(dict.fromkeys(real))[:size]
    kinds = ("cross road", "main road", "road", "street", "layout")
    while len(pats) < size:
        name = f"{ordinal(int(rng.integers(1, 60)))} {rng.choice(words)} {rng.choice(kinds)}"
        if name not in pats:
            pats.append(name)
    return pats


def matching(terms, texts: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(config.BENCH_SEED)
    real = [t.text for t in terms]
    rows = []
    for size in config.E6_GAZETTEER_SIZES:
        pats = padded_patterns(real, size, rng)
        t0 = time.perf_counter()
        ac = AhoCorasick(pats)
        build = time.perf_counter() - t0
        for rep in range(config.E6_TEXT_REPEATS):
            t0 = time.perf_counter()
            a = [ac.find(t) for t in texts]
            t_ac = time.perf_counter() - t0
            t0 = time.perf_counter()
            k = [kmp_find_all(t, pats) for t in texts]
            t_kmp = time.perf_counter() - t0
            if [sorted(x) for x in a] != [sorted(x) for x in k]:
                raise AssertionError("Aho-Corasick and KMP disagree")
            rows.append({"gazetteer_size": size, "synth_padded": max(0, size - len(real)),
                         "rep": rep, "n_texts": len(texts), "ac_build_s": build,
                         "ac_search_s": t_ac, "kmp_search_s": t_kmp, "ac_states": ac.n_states})
    return pd.DataFrame(rows)


def main() -> int:
    try:
        edges, trees, terms, comp = load()
    except FileNotFoundError as exc:
        print(f"missing input ({exc.filename}); run `make data` and `make complaints`",
              file=sys.stderr)
        return 1
    resolver = Resolver(terms, trees, edges)
    sample = comp.head(config.E6_N_COMPLAINTS)
    acc = accuracy(resolver, sample, oracle(trees, edges, sample))
    texts = [normalise(t) for t in comp["text"].head(config.E6_MATCH_TEXTS)]
    mt = matching(terms, texts)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    acc.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    mt.to_csv(config.BENCH_RESULTS / f"{NAME}_matching.csv", index=False)
    print(acc.round(3).to_string(index=False))
    med = mt.groupby("gazetteer_size")[["ac_search_s", "kmp_search_s"]].median()
    print((med * 1e3).round(1).rename(columns=lambda c: c[:-2] + "_ms").to_string())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a = acc.set_index("slice")
    r30 = f"{config.RESOLVER_RADIUS_M:.0f} m"
    a[["top1", "top3", "hit30", "hit30_when_auto"]].rename(columns={
        "top1": "exact tree (top-1)", "top3": "exact tree (top-3)",
        "hit30": f"dispatch within {r30}", "hit30_when_auto": f"within {r30} | auto-accepted",
    }).plot.barh(ax=a1, width=0.8)
    a1.invert_yaxis()
    a1.set_xlim(0, 1)
    a1.set_xlabel("fraction of SYNTHETIC complaints")
    a1.legend(fontsize=7, loc="lower right")
    a1.set_title(f"Resolver, n = {len(sample)} (text-only oracle top-1 "
                 f"{a.at['text only', 'oracle_top1_text']:.2f})")
    a2.loglog(med.index, med["ac_search_s"], "o-", label="Aho-Corasick (one pass)")
    a2.loglog(med.index, med["kmp_search_s"], "s-", label="repeated KMP (one pass per term)")
    a2.set_xlabel("gazetteer size (patterns; beyond real size padded with synth_ names)")
    a2.set_ylabel(f"time to scan {len(texts)} complaints (s)")
    a2.set_title("Multi-pattern matching")
    a2.legend()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv, {NAME}_matching.csv, report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
