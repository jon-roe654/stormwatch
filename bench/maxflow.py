"""Benchmark: Dinic vs push-relabel (numba) on random graphs and the dev-ward network.

Writes bench/results/maxflow.csv and report/figures/maxflow.png. Every flow value is
checked against networkx (reference only; allowed in bench/).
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
from stormwatch.graph import critical
from stormwatch.graph.impact import ward_inputs
from stormwatch.graph.maxflow import build_network, max_flow

NAME = "maxflow"
METHODS = ("dinic", "push_relabel")


def nx_value(net, s, t) -> float:
    G = nx.DiGraph()
    for a, b, c in zip(net.tails.tolist(), net.heads.tolist(), net.cap.tolist()):
        if a != b:
            G.add_edge(a, b, capacity=G[a][b]["capacity"] + c if G.has_edge(a, b) else c)
    if s not in G or t not in G:
        return 0.0
    return float(nx.maximum_flow_value(G, s, t))


def random_net(n: int, rng: np.random.Generator):
    m = n * config.BENCH_FLOW_DEGREE
    return build_network(n, rng.integers(0, n, m), rng.integers(0, n, m),
                         rng.integers(1, 100, m).astype(float))


def time_case(net, s, t, case: str, n_edges: int) -> list[dict]:
    ref = nx_value(net, s, t)
    rows = []
    for method in METHODS:
        max_flow(net, s, t, method)  # warm-up / JIT compile
        for rep in range(config.BENCH_FLOW_REPEATS):
            t0 = time.perf_counter()
            res = max_flow(net, s, t, method)
            ms = (time.perf_counter() - t0) * 1e3
            if not np.isclose(res.value, ref, rtol=1e-9, atol=1e-6):
                raise AssertionError(f"{case} {method}: {res.value} != networkx {ref}")
            rows.append({"case": case, "n": net.n, "m": n_edges, "method": method, "rep": rep,
                         "ms": ms, "value": res.value, "work": res.work})
    return rows


def main() -> int:
    rng = np.random.default_rng(config.BENCH_SEED)
    rows: list[dict] = []
    for n in config.BENCH_FLOW_SIZES:
        net = random_net(n, rng)
        rows += time_case(net, 0, n - 1, f"random n={n}", len(net.cap))
    p = config.DATA_PROCESSED
    try:
        nodes, edges = pd.read_parquet(p / "nodes.parquet"), pd.read_parquet(p / "edges.parquet")
        homes, hosp, pop = ward_inputs(nodes, edges, config.DEV_WARD)
        wn = critical.build_ward_network(nodes, edges, homes, hosp, pop)
        rows += time_case(wn.net, wn.s, wn.t, f"ward {config.DEV_WARD}", len(wn.net.cap))
    except (FileNotFoundError, LookupError) as exc:
        print(f"skipping ward case: {exc}", file=sys.stderr)
    df = pd.DataFrame(rows)
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    summ = df.groupby(["case", "method"], sort=False)["ms"].median().unstack()
    print(summ.round(2).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    summ[list(METHODS)].plot.bar(ax=ax, rot=0)
    ax.set_ylabel(f"median time (ms, {config.BENCH_FLOW_REPEATS} runs)")
    ax.set_yscale("log")
    ax.set_title("Max-flow: Dinic vs FIFO push-relabel (numba); values match networkx")
    ax.set_xlabel("")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
