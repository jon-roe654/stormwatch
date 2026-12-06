"""E1 (planners in replay), E4 (impact-weight ablation), E5 (re-planning speed).

E1: B0 FIFO, B1 random, B2 risk-greedy, B3 impact-greedy, Ours-G, Ours-ALNS on every
SYNTHETIC storm x crews {2, 4, 8} x lead {3, 6, 12} h (SPEC 8); harm captured (exact
product model and Monte Carlo with common random numbers), trees reached, access minutes
lost (cascade update on the real road graph); mean +/- 95% CI over storms.
E4: Ours-G with segment weight w = 1, w = road class capacity, w = min-cut criticality,
scored by Monte Carlo storms (E4_DRAWS draws) through the decremental cascade update.
E5: decrease-key throughput of binary / pairing / Fibonacci heaps, and warm-start
re-plan latency over hourly forecast ticks on the full ward with 6 crews.
Writes bench/results/e1_e4_e5_replay.csv and report/figures/e1_e4_e5_replay.png.
"""

from __future__ import annotations

import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.cascade import HospitalAccess
from stormwatch.graph.critical import edge_capacity
from stormwatch.graph.csr import from_frames
from stormwatch.heaps.fibonacci_heap import FibonacciHeap
from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap
from stormwatch.heaps.pairing_heap import PairingHeap
from stormwatch.plan import baselines
from stormwatch.plan.alns import alns
from stormwatch.plan.greedy import ours_greedy
from stormwatch.plan.replanner import Replanner
from stormwatch.plan.ward import _base, ward_instance, ward_tables
from stormwatch.sim.replay import evaluate

NAME = "e1_e4_e5_replay"


def access_tools():
    t = ward_tables()
    g = from_frames(t["nodes"], t["edges"])
    hosp = np.flatnonzero(t["nodes"]["is_hospital"].to_numpy())
    return (lambda: HospitalAccess(g, hosp)), t["trees"]["nearest_edge_id"].to_numpy()


def historical_fell(storm: int) -> np.ndarray:
    from stormwatch import config as c

    falls = pd.read_parquet(c.DATA_PROCESSED / "synth_falls.parquet")
    ids = set(falls.loc[falls["storm_id"] == storm, "tree_id"])
    return ward_tables()["trees"]["tree_id"].isin(ids).to_numpy()


def e1(access) -> list[dict]:
    rows = []
    for storm in range(config.SYNTH_N_STORMS):
        fell = historical_fell(storm)
        for crews in config.E1_CREWS:
            for lead_h in config.E1_LEADS_H:
                inst = ward_instance(storm, n_crews=crews, deadline=lead_h * 3600.0)
                rng = np.random.default_rng(storm)
                complaints = np.argsort(rng.exponential(1 / np.maximum(inst.q, 1e-6)))[:50]
                plans = {"B0 FIFO": lambda: baselines.fifo(inst, list(complaints)),  # noqa: B023
                         "B1 random": lambda: baselines.random_order(inst, storm),  # noqa: B023
                         "B2 risk": lambda: baselines.risk_greedy(inst, inst.q),  # noqa: B023
                         "B3 impact": lambda: baselines.impact_greedy(inst),  # noqa: B023
                         "Ours-G": lambda: ours_greedy(inst),  # noqa: B023
                         "Ours-ALNS": lambda: alns(inst, budget_s=2.0, seed=storm)[0]}  # noqa: B023
                for name, make in plans.items():
                    t0 = time.perf_counter()
                    sol = make()
                    secs = time.perf_counter() - t0
                    m = evaluate(inst, sol, np.random.default_rng(storm), draws=200, fell=fell,
                                 access=access if crews == 4 and lead_h == 6 else None)
                    m["harm_per_crew_hour"] = m["harm_captured_exact"] / (crews * lead_h)
                    rows.append({"exp": "E1", "storm": storm, "crews": crews, "lead_h": lead_h,
                                 "planner": name, "plan_s": secs, **m})
    return rows


def e1_real(access) -> list[dict]:
    """Historical mode on REAL reported falls (data/processed/fall_events.parquet, built by
    stormwatch/io/falls_news.py from a human-supplied CSV). Skipped when absent: real
    events are never invented. Risk still comes from each SYNTHETIC storm's model."""
    path = config.DATA_PROCESSED / "fall_events.parquet"
    if not path.exists():
        print("E1 historical mode: no fall_events.parquet (no real fall reports) - skipped")
        return []
    ev = pd.read_parquet(path)
    fell = ward_tables()["trees"]["tree_id"].isin(ev["matched_tree_id"].dropna()).to_numpy()
    if not fell.any():
        print("E1 historical mode: no real report matched a ward tree - skipped")
        return []
    rows = []
    for storm in range(config.SYNTH_N_STORMS):
        inst = ward_instance(storm, n_crews=4, deadline=6 * 3600.0)
        for name, sol in (("B2 risk", baselines.risk_greedy(inst, inst.q)),
                          ("B3 impact", baselines.impact_greedy(inst)),
                          ("Ours-G", ours_greedy(inst))):
            m = evaluate(inst, sol, np.random.default_rng(storm), draws=200, fell=fell,
                         access=access)
            rows.append({"exp": "E1-real", "storm": storm, "crews": 4, "lead_h": 6,
                         "planner": name, **m})
    return rows


def e4(access) -> list[dict]:
    """Impact-weight ablation, scored by Monte Carlo storms on the real road graph: each
    draw samples falls (inspected trees at (1 - rho) q), blocks fallen trees' edges with
    the decremental cascade update, and counts minutes of hospital access lost summed
    over all road nodes (a population proxy) plus nodes cut off entirely."""
    t = ward_tables()
    segs = np.unique(t["trees"]["nearest_edge_id"].to_numpy())
    cap = pd.Series(edge_capacity(t["edges"]), index=t["edges"]["edge_id"]).reindex(segs)
    variants = {"w = 1": np.ones(len(segs)), "w = road class": (cap / cap.max()).to_numpy(),
                "w = min-cut": _base(6 * 3600.0).weight}
    make, edge_of = access
    proto = make()
    base_acc = proto.access().copy()
    rows = []
    for storm in range(config.SYNTH_N_STORMS):
        ref = ward_instance(storm, n_crews=4, deadline=6 * 3600.0)
        rng = np.random.default_rng(storm)
        u = rng.random((config.E4_DRAWS, ref.n))  # common random numbers across variants
        for name, w in variants.items():
            inst = ward_instance(storm, n_crews=4, deadline=6 * 3600.0, weight=w)
            sol = ours_greedy(inst)
            insp = np.zeros(ref.n, dtype=bool)
            insp[[i for r in sol.routes for i in r]] = True
            p = np.where(insp, (1 - config.RHO) * ref.q, ref.q)
            lost, cut = [], []
            for d in range(config.E4_DRAWS):
                fallen = np.flatnonzero(u[d] < p)
                acc = copy.deepcopy(proto)  # cheaper than rebuilding the search tree
                if len(fallen):
                    acc.block_edges({edge_of[i] for i in fallen})
                a = acc.access()
                ok = np.isfinite(base_acc) & np.isfinite(a)
                lost.append(float((a[ok] - base_acc[ok]).sum() / 60.0))
                cut.append(int((np.isfinite(base_acc) & ~np.isfinite(a)).sum()))
            rows.append({"exp": "E4", "storm": storm, "planner": name,
                         "access_min_lost": float(np.mean(lost)),
                         "nodes_cut_off": float(np.mean(cut)), "inspected": int(insp.sum())})
    return rows


def e5() -> list[dict]:
    rows, rng = [], np.random.default_rng(0)
    n, ops = 20_000, 100_000
    for name, cls in (("binary", IndexedBinaryHeap), ("pairing", PairingHeap),
                      ("fibonacci", FibonacciHeap)):
        h = cls(n)
        keys = rng.uniform(0, 1e6, n)
        for i in range(n):
            h.push(i, float(keys[i]))
        t0 = time.perf_counter()
        for _ in range(ops):
            i = int(rng.integers(n))
            keys[i] *= 0.9
            h.decrease_key(i, float(keys[i]))
        dk = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(n // 4):
            h.pop()
        rows.append({"exp": "E5", "planner": f"heap {name}", "decrease_key_per_s": ops / dk,
                     "pop_us": (time.perf_counter() - t0) / (n // 4) * 1e6})
    inst = ward_instance(0, n_crews=6, deadline=6 * 3600.0)
    rp = Replanner(inst)
    for tick in range(6):
        if tick:
            idx = rng.choice(inst.n, inst.n // 5, replace=False)
            rp.forecast_tick(idx, inst.q[idx] * rng.uniform(0.6, 1.4, len(idx)))
        _, lat = rp.replan(seed=tick)
        rows.append({"exp": "E5", "planner": "replan", "tick": tick, "candidates": inst.n,
                     "crews": 6, "latency_s": lat})
    return rows


def main() -> int:
    access = access_tools()
    df = pd.DataFrame(e1(access) + e1_real(access) + e4(access) + e5())
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    e1d = df[df["exp"] == "E1"]
    e1s = e1d.groupby("planner")[["harm_captured_exact", "harm_captured_mc", "trees_reached",
                                  "plan_s"]].mean()
    print(e1s.round(3).to_string())
    # Headline: harm captured relative to FIFO at equal crews and time, per configuration.
    piv = e1d.pivot_table(index=["storm", "crews", "lead_h"], columns="planner",
                          values="harm_captured_exact")
    ratio = (piv["Ours-ALNS"] / piv["B0 FIFO"].clip(lower=1e-9)).groupby("crews").median()
    print("median Ours-ALNS / FIFO harm captured, by crews:", ratio.round(1).to_dict())
    print(df[df["exp"] == "E4"].groupby("planner")[["access_min_lost", "nodes_cut_off"]].mean()
          .round(3).to_string())
    e5d = df[df["exp"] == "E5"]
    print(e5d.dropna(axis=1, how="all").round(4).to_string(index=False))

    fig, axs = plt.subplots(1, 4, figsize=(21, 4.5))
    order = ["B0 FIFO", "B1 random", "B2 risk", "B3 impact", "Ours-G", "Ours-ALNS"]
    for name in order:
        g = e1d[(e1d["planner"] == name) & (e1d["lead_h"] == 6)]
        st = g.groupby("crews")["harm_captured_exact"].agg(["mean", ci95])
        axs[0].errorbar(st.index, st["mean"], yerr=st["ci95"], marker="o", capsize=3,
                        label=name)
    axs[0].set_xscale("log", base=2)
    axs[0].set_xticks(config.E1_CREWS, [str(c) for c in config.E1_CREWS])
    axs[0].set_xlabel("crews (lead time 6 h)")
    axs[0].set_ylabel("harm captured, exact model (mean +/- 95% CI, storms)")
    axs[0].set_title("E1: harm captured vs crews")
    axs[0].legend(fontsize=7)
    for name in order:
        g = e1d[(e1d["planner"] == name) & (e1d["crews"] == 4)]
        st = g.groupby("lead_h")["harm_captured_exact"].agg(["mean", ci95])
        axs[1].errorbar(st.index, st["mean"], yerr=st["ci95"], marker="o", capsize=3,
                        label=name)
    axs[1].set_xlabel("lead time before the storm (h), 4 crews")
    axs[1].set_title("E1: harm captured vs lead time")
    e4s = df[df["exp"] == "E4"].groupby("planner")["access_min_lost"].mean()
    e4s.reindex(["w = 1", "w = road class", "w = min-cut"]).plot.bar(ax=axs[2], rot=0,
                                                                     color="tab:red")
    axs[2].set_ylabel("node-minutes of hospital access lost / storm")
    axs[2].set_title("E4: impact-weight ablation (lower = better)")
    heaps = e5d[e5d["planner"].str.startswith("heap")]
    axs[3].bar(heaps["planner"], heaps["decrease_key_per_s"] / 1e3)
    axs[3].set_ylabel("decrease-keys per ms")
    lat = e5d[e5d["planner"] == "replan"]["latency_s"]
    axs[3].set_title(f"E5: heaps; re-plan p50 {lat.median():.2f} s, p95 {lat.quantile(.95):.2f} s")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


def ci95(x: pd.Series) -> float:
    """Half-width of a t-based 95% confidence interval of the mean."""
    from scipy.stats import t

    return float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
