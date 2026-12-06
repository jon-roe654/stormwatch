"""E2 (ALNS vs exact ILP gap) and E3 (submodular greedy vs modular B3 on exact harm).

E2: random ward sub-instances (n trees, 2 crews), modular objective so the ILP is exact.
E3: clustered-risk sub-instances (many trees per segment) vs random ones; every planner is
scored on the exact product model. Risk is from SYNTHETIC storms.
Writes bench/results/e2_e3_planning.csv and report/figures/e2_e3_planning.png.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.plan import baselines
from stormwatch.plan.alns import alns
from stormwatch.plan.greedy import ours_greedy
from stormwatch.plan.objective import exact_prevented
from stormwatch.plan.orienteering_ilp import solve_ilp
from stormwatch.plan.ward import ward_instance

NAME = "e2_e3_planning"
E2_INSTANCES, E2_N, E2_ILP_S, E3_SEEDS, E3_N = 12, (8, 10, 12), 60.0, 10, 60


def e2(rng) -> list[dict]:
    rows = []
    for k in range(E2_INSTANCES):
        inst = ward_instance(k % config.SYNTH_N_STORMS, n_crews=2, deadline=config.E2_LEAD_S)
        pos = np.flatnonzero(inst.q > 0)
        sub = inst.subset(rng.choice(pos, E2_N[k % len(E2_N)], replace=False))
        ilp = solve_ilp(sub, time_limit_s=E2_ILP_S)
        t0 = time.perf_counter()
        a, _ = alns(sub, budget_s=1.0, mode="modular", seed=k)
        rows.append({"exp": "E2", "instance": k, "n": sub.n, "ilp": ilp["objective"],
                     "ilp_optimal": ilp["optimal"], "ilp_s": ilp["seconds"], "alns": a.value,
                     "alns_s": time.perf_counter() - t0,
                     "gap": (ilp["objective"] - a.value) / max(ilp["objective"], 1e-12)})
    return rows


def e3(rng) -> list[dict]:
    rows = []
    for seed in range(E3_SEEDS):
        inst = ward_instance(seed % config.SYNTH_N_STORMS, n_crews=2, deadline=1800.0)
        segs, counts = np.unique(inst.seg[inst.q > 0], return_counts=True)
        busy = segs[counts >= 5]
        for kind in ("clustered", "random"):
            if kind == "clustered":
                pool = np.flatnonzero(np.isin(inst.seg, busy) & (inst.q > 0))
            else:
                pool = np.flatnonzero(inst.q > 0)
            sub = inst.subset(rng.choice(pool, min(E3_N, len(pool)), replace=False))
            sols = {"Ours-G": ours_greedy(sub), "B3 impact-greedy": baselines.impact_greedy(sub),
                    "B2 risk-greedy": baselines.risk_greedy(sub, sub.q)}
            for name, s in sols.items():
                chosen = [i for r in s.routes for i in r]
                rows.append({"exp": "E3", "seed": seed, "risk": kind, "planner": name,
                             "exact_prevented": exact_prevented(sub.q, sub.seg, sub.weight, chosen),
                             "surrogate": s.value, "stops": len(chosen)})
    return rows


def main() -> int:
    rng = np.random.default_rng(config.BENCH_SEED)
    r2, r3 = pd.DataFrame(e2(rng)), pd.DataFrame(e3(rng))
    config.BENCH_RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([r2, r3]).to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)
    print(r2[["n", "ilp_optimal", "ilp_s", "alns_s", "gap"]].round(4).to_string(index=False))
    e3s = r3.groupby(["risk", "planner"])["exact_prevented"].mean().unstack()
    print(e3s.round(4).to_string())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.scatter(r2["n"], 100 * r2["gap"], c=np.where(r2["ilp_optimal"], "tab:green", "tab:orange"))
    a1.axhline(5, color="k", ls="--", label="5% target")
    a1.set_xlabel("trees in instance")
    a1.set_ylabel("ALNS gap vs ILP (%)")
    a1.set_title("E2: ALNS (1 s) vs exact ILP (green = proven optimal)")
    a1.legend()
    e3s.plot.bar(ax=a2, rot=0)
    a2.set_ylabel("harm prevented, exact product model")
    a2.set_title("E3: submodular Ours-G vs modular baselines")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
