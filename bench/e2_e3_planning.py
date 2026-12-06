"""E2 (ALNS vs exact ILP gap) and E3 (submodular greedy vs modular B3 on exact harm).

E2: random ward sub-instances (n = 10..30 trees, 2 crews, 2 h), modular objective so the
ILP is exact; gap of ALNS (1 s) and of the greedy to the ILP (60 s limit), plus the
ILP's LP-relaxation upper bound and gap-to-bound when it stops at the time limit.
E3: clustered-risk sub-instances (segments holding >= 5 risky trees) vs random ones, 3 h
deadline so crews make ~20 stops; every planner is scored on the exact product model;
paired Wilcoxon signed-rank test Ours-G vs B3 over E3_N_SEEDS seeds. Risk is from
SYNTHETIC storms.
Writes bench/results/e2_e3_planning.csv and report/figures/e2_e3_planning.png.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from stormwatch import config
from stormwatch.plan import baselines
from stormwatch.plan.alns import alns
from stormwatch.plan.greedy import ours_greedy
from stormwatch.plan.objective import exact_prevented
from stormwatch.plan.orienteering_ilp import solve_ilp
from stormwatch.plan.ward import ward_instance

NAME = "e2_e3_planning"
E2_PER_SIZE, E2_N, E2_ILP_S = 4, (10, 15, 20, 25, 30), 60.0
E3_SEEDS, E3_N, E3_DEADLINE_S = config.E3_N_SEEDS, 80, 3 * 3600.0


def e2(rng) -> list[dict]:
    rows = []
    k = 0
    for n in E2_N:
        for _ in range(E2_PER_SIZE):
            inst = ward_instance(k % config.SYNTH_N_STORMS, n_crews=2,
                                 deadline=config.E2_LEAD_S)
            pos = np.flatnonzero(inst.q > 0)
            sub = inst.subset(rng.choice(pos, n, replace=False))
            ilp = solve_ilp(sub, time_limit_s=E2_ILP_S)
            t0 = time.perf_counter()
            a, _ = alns(sub, budget_s=1.0, mode="modular", seed=k)
            a_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            g = ours_greedy(sub)
            g_s = time.perf_counter() - t0
            gm = modular_value(sub, [i for r in g.routes for i in r])
            best = max(ilp["objective"], 1e-12)
            rows.append({"exp": "E2", "instance": k, "n": sub.n, "ilp": ilp["objective"],
                         "ilp_optimal": ilp["optimal"], "ilp_s": ilp["seconds"],
                         "lp_bound": ilp["lp_bound"], "gap_to_bound": ilp["gap_to_bound"],
                         "alns": a.value, "alns_s": a_s, "greedy": gm, "greedy_s": g_s,
                         "gap": (ilp["objective"] - a.value) / best,
                         "greedy_gap": (ilp["objective"] - gm) / best})
            k += 1
    return rows


def modular_value(inst, chosen: list[int]) -> float:
    """The ILP's linear objective sum W_seg(i) rho q_i over chosen trees."""
    c = np.asarray(chosen, dtype=np.int64)
    return float((inst.weight[inst.seg[c]] * config.RHO * inst.q[c]).sum()) if len(c) else 0.0


def e3(rng) -> list[dict]:
    rows = []
    for seed in range(E3_SEEDS):
        inst = ward_instance(seed % config.SYNTH_N_STORMS, n_crews=2, deadline=E3_DEADLINE_S)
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
    print(r2.groupby("n")[["ilp_optimal", "ilp_s", "alns_s", "gap", "greedy_gap"]].agg(
        ["mean", "max"]).round(4).to_string())
    e3s = r3.groupby(["risk", "planner"])["exact_prevented"].mean().unstack()
    print(e3s.round(4).to_string())
    tests = []
    for kind, g in r3.groupby("risk"):
        piv = g.pivot(index="seed", columns="planner", values="exact_prevented")
        d = piv["Ours-G"] - piv["B3 impact-greedy"]
        stat = wilcoxon(piv["Ours-G"], piv["B3 impact-greedy"], alternative="greater")
        tests.append({"exp": "E3-test", "risk": kind, "mean_rel_gain":
                      float((d / piv["B3 impact-greedy"]).mean()), "wins": int((d > 0).sum()),
                      "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
                      "wilcoxon_p": float(stat.pvalue)})
    tests = pd.DataFrame(tests)
    print(tests.round(4).to_string(index=False))
    pd.concat([r2, r3, tests]).to_csv(config.BENCH_RESULTS / f"{NAME}.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    jit = rng.uniform(-0.6, 0.6, len(r2))
    a1.scatter(r2["n"] + jit, 100 * r2["gap"], marker="o",
               c=np.where(r2["ilp_optimal"], "tab:green", "tab:orange"),
               label="ALNS 1 s (green: ILP proven optimal)")
    a1.scatter(r2["n"] - jit, 100 * r2["greedy_gap"], marker="x", c="tab:gray",
               label="lazy greedy")
    a1.axhline(5, color="k", ls="--", label="5% target")
    a1.axhline(0, color="0.7", lw=0.8)
    a1.set_xlabel("trees in instance")
    a1.set_ylabel("gap to ILP incumbent (%) (< 0: beats a timed-out ILP)")
    a1.set_title(f"E2: heuristics vs exact ILP ({E2_ILP_S:.0f} s limit)")
    a1.legend(fontsize=8)
    e3s.plot.bar(ax=a2, rot=0)
    a2.set_ylabel("harm prevented, exact product model")
    t = tests.set_index("risk")
    a2.set_title("E3: Ours-G vs B3 " + ", ".join(
        f"{k}: +{100 * t.at[k, 'mean_rel_gain']:.1f}% (p={t.at[k, 'wilcoxon_p']:.1g})"
        for k in t.index), fontsize=9)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{NAME}.png", dpi=150, bbox_inches="tight")
    print(f"wrote bench/results/{NAME}.csv and report/figures/{NAME}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
