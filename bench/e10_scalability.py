"""E10: scalability of every core algorithm, log-log runtime vs input size (SPEC 8).

Inputs are SYNTHETIC road-like graphs (a jittered grid: 4-neighbour lattice with random
travel times and 5% of edges removed, the degree profile of a city drive network) up to
E10_GRAPH_SIZES nodes, and SYNTHETIC tree points with Bengaluru's density up to the
census size (~6.8 lakh trees). For each stage the fitted log-log slope is compared with
the theoretical exponent:
  Dijkstra (binary heap, full SSSP)    O(m log n)      slope ~ 1.0-1.1
  ALT A* point query                   << Dijkstra     nodes settled ratio
  Dinic max-flow on the grid           O(V^2 E) worst; fast in practice
  k-d tree build / kNN query           O(n log n) / O(log n)
  lazy greedy selection                O(n log n) gain evaluations
  Aho-Corasick build / scan            O(sum |p|) / O(text + z)
Writes bench/results/e10_scalability.csv and report/figures/e10_scalability.png.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.astar_alt import astar, select_landmarks
from stormwatch.graph.csr import from_arrays
from stormwatch.graph.dijkstra import dijkstra
from stormwatch.graph.maxflow import build_network, max_flow
from stormwatch.plan.greedy import lazy_greedy
from stormwatch.plan.objective import Objective
from stormwatch.spatial.kdtree import KDTree
from stormwatch.strings.aho_corasick import AhoCorasick

NAME = "e10_scalability"


def synth_grid(n_target: int, rng: np.random.Generator):
    """Road-like synthetic graph: side x side lattice, both directions, 5% edges dropped."""
    side = int(np.sqrt(n_target))
    idx = np.arange(side * side).reshape(side, side)
    t = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    h = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    keep = rng.random(len(t)) > config.E10_DROP_EDGES
    t, h = t[keep], h[keep]
    w = rng.uniform(10.0, 60.0, len(t))  # seconds per block
    g = from_arrays(side * side, np.concatenate([t, h]), np.concatenate([h, t]),
                    np.concatenate([w, w]))
    return g, side


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def graph_rows(rng) -> list[dict]:
    rows = []
    gw, _ = synth_grid(100, rng)  # compile every numba kernel before timing anything
    dijkstra(gw, 0)
    astar(gw, 0, gw.n - 1, select_landmarks(gw, 2))
    tw = np.repeat(np.arange(gw.n), np.diff(gw.indptr))
    max_flow(build_network(gw.n, tw, gw.indices, np.ones(gw.m)), 0, gw.n - 1, "dinic")
    for n in config.E10_GRAPH_SIZES:
        g, _ = synth_grid(n, rng)
        dijkstra(g, 0)  # compile once
        srcs = rng.integers(0, g.n, config.E10_QUERIES)
        ts = [timed(dijkstra, g, int(s))[1] for s in srcs]
        rows.append({"stage": "Dijkstra SSSP", "n": g.n, "m": g.m, "seconds": np.median(ts)})
        lm, t_lm = timed(select_landmarks, g, config.N_LANDMARKS)
        pairs = rng.integers(0, g.n, (config.E10_QUERIES, 2))
        sd, sa, td, ta = [], [], [], []
        for s, t in pairs:
            r, dt = timed(dijkstra, g, int(s), int(t))
            sd.append(r.settled)
            td.append(dt)
            r2, dt2 = timed(astar, g, int(s), int(t), lm)
            sa.append(r2.settled)
            ta.append(dt2)
        rows.append({"stage": "Dijkstra point query", "n": g.n, "m": g.m,
                     "seconds": np.median(td), "settled": np.median(sd)})
        rows.append({"stage": "ALT A* point query", "n": g.n, "m": g.m,
                     "seconds": np.median(ta), "settled": np.median(sa),
                     "preprocess_s": t_lm})
        if n <= config.E10_FLOW_MAX:
            cap = rng.integers(1, 10, g.m).astype(float)
            tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
            net = build_network(g.n, tails, g.indices, cap)
            _, dt = timed(max_flow, net, 0, g.n - 1, "dinic")
            rows.append({"stage": "Dinic max-flow", "n": g.n, "m": g.m, "seconds": dt})
    return rows


def spatial_rows(rng) -> list[dict]:
    rows = []
    for n in config.E10_POINT_SIZES:
        side = np.sqrt(n / config.E10_TREE_DENSITY_PER_KM2) * 1000.0  # metres
        pts = rng.uniform(0, side, (n, 2))
        kd, dt = timed(KDTree, pts)
        rows.append({"stage": "k-d tree build", "n": n, "seconds": dt})
        qs = rng.uniform(0, side, (config.E10_QUERIES * 10, 2))
        t0 = time.perf_counter()
        for q in qs:
            kd.query(q, 5)
        rows.append({"stage": "k-d tree 5-NN query", "n": n,
                     "seconds": (time.perf_counter() - t0) / len(qs)})
    return rows


def planning_rows(rng) -> list[dict]:
    rows = []
    for n in config.E10_CANDIDATES:
        n_seg = max(1, n // 5)
        q = rng.beta(0.5, 8.0, n)
        seg = rng.integers(0, n_seg, n)
        w = rng.uniform(0.05, 2.0, n_seg)
        cost = rng.uniform(900.0, 2400.0, n)
        budget = 0.1 * cost.sum()
        (_, evals), dt = timed(lazy_greedy, Objective(q, seg, w), cost, budget)
        rows.append({"stage": "lazy greedy selection", "n": n, "seconds": dt,
                     "evaluations": evals})
    return rows


def string_rows(rng) -> list[dict]:
    rows = []
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz "))
    text = "".join(rng.choice(letters, config.E10_TEXT_LEN))
    for k in config.E10_PATTERNS:
        pats = ["".join(rng.choice(letters[:-1], rng.integers(6, 20))) for _ in range(k)]
        ac, t_b = timed(AhoCorasick, pats)
        _, t_s = timed(ac.find, text)
        rows.append({"stage": "Aho-Corasick build", "n": k, "seconds": t_b})
        rows.append({"stage": "Aho-Corasick scan (fixed text)", "n": k, "seconds": t_s})
    return rows


def slope(g: pd.DataFrame) -> float:
    x, y = np.log(g["n"].to_numpy(float)), np.log(g["seconds"].to_numpy(float))
    return float(np.polyfit(x, y, 1)[0]) if len(g) > 1 else float("nan")


THEORY = {"Dijkstra SSSP": 1.0, "Dijkstra point query": 1.0, "ALT A* point query": 1.0,
          "Dinic max-flow": 1.5, "k-d tree build": 1.0, "k-d tree 5-NN query": 0.0,
          "lazy greedy selection": 1.0, "Aho-Corasick build": 1.0,
          "Aho-Corasick scan (fixed text)": 0.0}


def main() -> int:
    rng = np.random.default_rng(config.BENCH_SEED)
    df = pd.DataFrame(graph_rows(rng) + spatial_rows(rng) + planning_rows(rng)
                      + string_rows(rng))
    fits = pd.DataFrame([{"stage": s, "fitted_slope": slope(g), "theory_slope": THEORY[s]}
                         for s, g in df.groupby("stage")])
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.merge(fits, on="stage").to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    print(fits.round(2).to_string(index=False))
    alt = df[df["stage"].str.contains("point query")].pivot(index="n", columns="stage",
                                                            values="settled")
    print((alt["Dijkstra point query"] / alt["ALT A* point query"]).round(1).to_string())

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    groups = [("graph", ["Dijkstra SSSP", "Dijkstra point query", "ALT A* point query",
                         "Dinic max-flow"]),
              ("spatial / planning", ["k-d tree build", "k-d tree 5-NN query",
                                      "lazy greedy selection"]),
              ("strings", ["Aho-Corasick build", "Aho-Corasick scan (fixed text)"])]
    slopes = fits.set_index("stage")["fitted_slope"]
    for ax, (title, stages) in zip(axs, groups):
        for s in stages:
            g = df[df["stage"] == s]
            ax.loglog(g["n"], g["seconds"], "o-", label=f"{s} (slope {slopes[s]:.2f})")
        ax.set_xlabel("input size n (nodes / points / candidates / patterns)")
        ax.set_ylabel("seconds")
        ax.set_title(f"E10 scalability: {title} (SYNTHETIC inputs)")
        ax.legend(fontsize=7)
    axs[1].axvline(config.E10_CITY_TREES, color="0.6", ls=":", label="Bengaluru census size")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
