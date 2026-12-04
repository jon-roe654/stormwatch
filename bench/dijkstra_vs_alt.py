"""Benchmark: Dijkstra (binary / pairing heap) vs ALT A* on the dev-ward road graph.

Writes bench/results/dijkstra_vs_alt.csv (one row per pair x method) and
report/figures/dijkstra_vs_alt.png. Every distance is checked against networkx.
"""

from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.astar_alt import astar, select_landmarks
from stormwatch.graph.csr import from_frames
from stormwatch.graph.dijkstra import dijkstra, dijkstra_pairing

NAME = "dijkstra_vs_alt"


def main() -> int:
    npath, epath = config.DATA_PROCESSED / "nodes.parquet", config.DATA_PROCESSED / "edges.parquet"
    if not (npath.exists() and epath.exists()):
        print("run `make data` first", file=sys.stderr)
        return 1
    nodes, edges = pd.read_parquet(npath), pd.read_parquet(epath)
    g = from_frames(nodes, edges)
    t0 = time.perf_counter()
    lm = select_landmarks(g)
    prep_s = time.perf_counter() - t0
    G = nx.MultiDiGraph()
    G.add_weighted_edges_from(zip(edges["u"], edges["v"], edges["travel_s"]))

    methods = {
        "dijkstra_binary_numba": (lambda s, t: dijkstra(g, s, t, use_numba=True), None),
        "alt_numba": (lambda s, t: astar(g, s, t, lm, use_numba=True), None),
        "dijkstra_binary_python": (lambda s, t: dijkstra(g, s, t, use_numba=False),
                                   config.BENCH_N_PAIRS_PY),
        "dijkstra_pairing_python": (lambda s, t: dijkstra_pairing(g, s, t),
                                    config.BENCH_N_PAIRS_PY),
        "alt_python": (lambda s, t: astar(g, s, t, lm, use_numba=False),
                       config.BENCH_N_PAIRS_PY),
    }
    dijkstra(g, 0, 1, use_numba=True)  # compile / load numba cache before timing
    astar(g, 0, 1, lm, use_numba=True)

    rng = np.random.default_rng(config.BENCH_SEED)
    pairs = rng.integers(0, g.n, size=(config.BENCH_N_PAIRS, 2))
    rows = []
    for p, (s, t) in enumerate(pairs):
        s, t = int(s), int(t)
        try:
            ref = nx.dijkstra_path_length(G, int(g.node_ids[s]), int(g.node_ids[t]))
        except nx.NetworkXNoPath:
            ref = np.inf
        for name, (fn, limit) in methods.items():
            if limit is not None and p >= limit:
                continue
            t1 = time.perf_counter_ns()
            res = fn(s, t)
            us = (time.perf_counter_ns() - t1) / 1e3
            d = res.dist[t]
            ok = (d == ref) or (np.isfinite(ref) and abs(d - ref) <= 1e-9 * max(1.0, ref))
            rows.append({"pair": p, "source": s, "target": t, "method": name,
                         "settled": res.settled, "time_us": us, "dist_s": d, "matches_nx": ok})
    df = pd.DataFrame(rows)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)

    summary = df.groupby("method").agg(
        pairs=("pair", "count"), all_match_nx=("matches_nx", "all"),
        settled_median=("settled", "median"), settled_mean=("settled", "mean"),
        time_us_median=("time_us", "median"), time_us_p95=("time_us", lambda x: x.quantile(.95)),
    ).reindex(list(methods))
    print(f"graph: {g.n:,} nodes, {g.m:,} edges; {len(lm.nodes)} landmarks in {prep_s:.2f} s")
    print(summary.round(1).to_string())
    _plot(df, list(methods), g, len(lm.nodes))
    return 0 if bool(df["matches_nx"].all()) else 2


def _plot(df: pd.DataFrame, order: list[str], g, n_lm: int) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [m.replace("_", "\n") for m in order]
    a1.boxplot([df.loc[df.method == m, "settled"] for m in order], showfliers=False)
    a1.set_xticks(range(1, len(order) + 1), labels, fontsize=8)
    a1.set_ylabel("nodes settled per query")
    a1.set_title("Search effort")
    med = [df.loc[df.method == m, "time_us"].median() for m in order]
    a2.bar(range(len(order)), med, color=["tab:blue", "tab:orange", "tab:blue", "tab:green",
                                           "tab:orange"])
    a2.set_xticks(range(len(order)), labels, fontsize=8)
    a2.set_yscale("log")
    a2.set_ylabel("median query time (µs, log scale)")
    a2.set_title("Query time")
    fig.suptitle(f"Point-to-point queries, dev ward graph ({g.n:,} nodes, {g.m:,} edges, "
                 f"{n_lm} landmarks)")
    fig.tight_layout()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150)


if __name__ == "__main__":
    raise SystemExit(main())
