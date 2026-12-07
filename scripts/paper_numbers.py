"""Write report/paper/numbers.tex: every number quoted in the paper, read from bench CSVs.

Run after `make bench`; `make paper` then compiles report/paper/stormwatch.tex. Nothing
in the paper is typed by hand, so the text cannot drift from the experiments.
"""

from __future__ import annotations

import pandas as pd

from stormwatch import config

R = config.BENCH_RESULTS
OUT = config.ROOT / "report" / "paper" / "numbers.tex"


def fmt(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}\\%"


def main() -> int:
    m: dict[str, str] = {}
    t = pd.read_parquet(config.DATA_PROCESSED / "trees.parquet")
    n = pd.read_parquet(config.DATA_PROCESSED / "nodes.parquet")
    e = pd.read_parquet(config.DATA_PROCESSED / "edges.parquet")
    m["nTrees"], m["nNodes"], m["nEdges"] = f"{len(t):,}", f"{len(n):,}", f"{len(e):,}"
    m["nHosp"] = str(int(n["is_hospital"].sum()))

    d = pd.read_csv(R / "dijkstra_vs_alt.csv")
    g = d.groupby("method")[["settled", "time_us"]].median()
    m["dijSettled"] = f"{g.at['dijkstra_binary_numba', 'settled']:.0f}"
    m["altSettled"] = f"{g.at['alt_numba', 'settled']:.0f}"
    m["altSpeedup"] = fmt(g.at["dijkstra_binary_numba", "time_us"] / g.at["alt_numba", "time_us"], 1)
    m["dijMatch"] = pct(d["matches_nx"].mean())

    mf = pd.read_csv(R / "maxflow.csv")
    w = mf[mf["case"].str.startswith("ward")].groupby("method")["ms"].median()
    m["dinicWardMs"], m["prWardMs"] = fmt(w["dinic"], 1), fmt(w["push_relabel"], 1)

    e6 = pd.read_csv(R / "e6_resolver.csv").set_index("slice")
    m["rGpsHit"] = pct(e6.at["gps", "hit30"])
    m["rGpsErr"] = fmt(e6.at["gps", "median_err_m"], 1)
    m["rTextHit"] = pct(e6.at["text only", "hit30"])
    m["rTextOracle"] = pct(e6.at["text only", "oracle_hit30_text"])
    m["rTextFrac"] = pct(e6.at["text only", "hit30"] / e6.at["text only", "oracle_hit30_text"])
    m["rOracleTop"] = pct(e6.at["text only", "oracle_top1_text"], 1)
    m["rTopOne"] = pct(e6.at["all", "top1"], 1)
    m["rAutoHit"] = pct(e6.at["all", "hit30_when_auto"])
    m["rReview"] = pct(e6.at["all", "review_rate"])
    m["rKanglish"] = pct(e6.at["kanglish", "hit30"])
    m["rMs"] = fmt(e6.at["all", "median_ms"], 0)
    mt = pd.read_csv(R / "e6_resolver_matching.csv").groupby("gazetteer_size")[
        ["ac_search_s", "kmp_search_s"]].median()
    big = mt.index.max()
    m["acSpeedup"] = f"{mt.at[big, 'kmp_search_s'] / mt.at[big, 'ac_search_s']:,.0f}"
    m["acPatterns"] = f"{big:,}"

    e7 = pd.read_csv(R / "e7_dedup.csv")
    s7 = e7.groupby(["density_per_km2", "method"])["f1"].mean().unstack()
    ours = next(c for c in s7.columns if c.startswith("ours"))
    spec = next(c for c in s7.columns if c.startswith("SPEC"))
    text = next(c for c in s7.columns if c.startswith("text"))
    lo, hi = s7.index.min(), s7.index.max()
    m["dLoDens"], m["dHiDens"] = f"{lo:g}", f"{hi:g}"
    m["dOursLo"], m["dSpecLo"], m["dTextLo"] = (fmt(s7.at[lo, c]) for c in (ours, spec, text))
    m["dOursHi"], m["dSpecHi"], m["dTextHi"] = (fmt(s7.at[hi, c]) for c in (ours, spec, text))
    m["dWins"] = str(int((s7[ours] >= s7[spec] - 1e-9).sum()))
    m["dBands"] = str(len(s7))
    m["lshFrac"] = pct(e7["lsh_candidate_fraction"].iloc[0], 1)
    m["lshRecall"] = pct(e7["lsh_recall_of_true_pairs"].iloc[0])

    e8 = pd.read_csv(R / "e8_abstention.csv")
    c = e8[e8["section"] == "conformal"].groupby("variant")[
        ["coverage", "coverage_falls", "screened_in_rate"]].mean()
    mond = "pooled LOSO, Mondrian (ours)"
    m["cMondFalls"] = pct(c.at[mond, "coverage_falls"])
    m["cMondScreen"] = pct(c.at[mond, "screened_in_rate"])
    for key, name in (("cSev", "Mondrian by gust tercile"), ("cWtd", "weighted Mondrian (shift)")):
        if name in c.index:  # Phase 2c variants
            m[key + "Falls"] = pct(c.at[name, "coverage_falls"])
            m[key + "Screen"] = pct(c.at[name, "screened_in_rate"])
    m["cMargFalls"] = pct(c.at["pooled LOSO, marginal", "coverage_falls"])
    m["cMargAll"] = pct(c.at["pooled LOSO, marginal", "coverage"])
    m["cNextFalls"] = pct(c.at["next storm, marginal", "coverage_falls"])
    ag = e8[e8["section"] == "agreement"].set_index("comparison")["alpha_ordinal"]
    m["aHuman"] = fmt(ag["rater vs rater (human ceiling)"])
    m["aModel"] = fmt(ag["model vs raters"])
    m["aDS"] = fmt(ag["Dawid-Skene consensus vs raters"])
    m["aEnt"] = pct(ag["trees over DS entropy tau (abstain: RATERS)"], 1)

    e9 = pd.read_csv(R / "e9_calibration.csv")
    s9 = e9[e9["split"] == "leave-one-storm-out"].groupby("model")[["auroc", "brier", "ece"]].mean()
    for k, name in (("prior", "Prior"), ("gbm", "Gbm"), ("gbm_isotonic", "Iso")):
        m[f"auc{name}"] = fmt(s9.at[k, "auroc"], 3)
        m[f"ece{name}"] = fmt(s9.at[k, "ece"], 4)
        m[f"brier{name}"] = fmt(s9.at[k, "brier"], 4)

    pl = pd.read_csv(R / "e2_e3_planning.csv")
    e2 = pl[pl["exp"] == "E2"]
    m["eTwoN"] = str(len(e2))
    m["eTwoOpt"] = str(int(e2["ilp_optimal"].astype(bool).sum()))
    m["eTwoMaxN"] = str(int(e2["n"].max()))
    opt = e2[e2["ilp_optimal"].astype(bool)]
    m["eTwoOptN"] = str(int(opt["n"].max())) if len(opt) else "0"
    m["eTwoGapMean"] = pct(opt["gap"].clip(lower=0).mean(), 2) if len(opt) else "n/a"
    m["eTwoGreedyGap"] = pct(opt["greedy_gap"].clip(lower=0).mean(), 2) if len(opt) else "n/a"
    rest = e2[~e2["ilp_optimal"].astype(bool)]
    m["eTwoBeatCount"] = f"{int((rest['gap'] < 0).sum())}/{len(rest)}"
    m["eTwoBeatMax"] = pct(-rest["gap"].min(), 0) if len(rest) else "0\\%"
    m["eTwoBeatMed"] = pct(-rest["gap"].median(), 0) if len(rest) else "0\\%"
    m["eTwoIlpMax"] = fmt(e2["ilp_s"].max(), 0)
    tests = pl[pl["exp"] == "E3-test"].set_index("risk")
    for k, name in (("clustered", "Cl"), ("random", "Rd")):
        m[f"eThreeGain{name}"] = pct(tests.at[k, "mean_rel_gain"], 1)
        m[f"eThreeP{name}"] = f"{tests.at[k, 'wilcoxon_p']:.1g}"
        m[f"eThreeWins{name}"] = (f"{int(tests.at[k, 'wins'])}/"
                                  f"{int(tests.at[k, 'wins'] + tests.at[k, 'ties'] + tests.at[k, 'losses'])}")

    e1 = pd.read_csv(R / "e1_e4_e5_replay.csv")
    a = e1[e1["exp"] == "E1"]
    piv = a.pivot_table(index=["storm", "crews", "lead_h"], columns="planner",
                        values="harm_captured_exact")
    m["eOneRatio"] = fmt((piv["Ours-ALNS"] / piv["B0 FIFO"].clip(lower=1e-9)).median(), 1)
    mean = a.groupby("planner")["harm_captured_exact"].mean()
    for k, name in (("B0 FIFO", "Fifo"), ("B2 risk", "Risk"), ("B3 impact", "Impact"),
                    ("Ours-G", "OursG"), ("Ours-ALNS", "Alns")):
        m[f"h{name}"] = pct(mean[k], 1)
    m["eOneConfigs"] = str(len(piv))
    e4 = e1[e1["exp"] == "E4"].groupby("planner")["access_min_lost"].mean()
    m["eFourCut"] = pct(1 - e4["w = min-cut"] / e4["w = 1"])
    m["eFourCutRoad"] = pct(1 - e4["w = min-cut"] / e4["w = road class"])
    e5 = e1[e1["exp"] == "E5"]
    lat = e5[e5["planner"] == "replan"]["latency_s"]
    m["rpPfifty"], m["rpPninetyfive"] = fmt(lat.median()), fmt(lat.quantile(0.95))
    h = e5[e5["planner"].str.startswith("heap")].set_index("planner")["decrease_key_per_s"]
    m["fibOverBin"] = fmt(h["heap fibonacci"] / h["heap binary"], 2)

    e10 = pd.read_csv(R / "e10_scalability.csv").drop_duplicates("stage").set_index("stage")
    for k, name in (("Dijkstra SSSP", "Dij"), ("k-d tree build", "Kd"),
                    ("lazy greedy selection", "Greedy"), ("Dinic max-flow", "Dinic"),
                    ("Aho-Corasick build", "Ac")):
        m[f"slope{name}"] = fmt(e10.at[k, "fitted_slope"])
    e10f = pd.read_csv(R / "e10_scalability.csv")
    big = e10f[e10f["stage"] == "Dijkstra SSSP"]["n"].max()
    m["eTenBigN"] = f"{big:,}"
    m["eTenBigMs"] = fmt(1e3 * e10f[(e10f["stage"] == "Dijkstra SSSP") & (e10f["n"] == big)]
                         ["seconds"].iloc[0], 0)
    kd = e10f[e10f["stage"] == "k-d tree build"]
    m["eTenKdS"] = fmt(kd["seconds"].iloc[-1], 2)
    m["eTenKdN"] = f"{kd['n'].iloc[-1]:,}"
    alt = e10f[e10f["stage"].str.contains("point query")].pivot(index="n", columns="stage",
                                                                 values="settled")
    m["eTenAltRatio"] = fmt((alt["Dijkstra point query"] / alt["ALT A* point query"]).iloc[-1], 0)

    cp = pd.read_csv(R / "city_plan.csv")  # real ward graphs, one process per ward
    m["cityWards"] = str(len(cp))
    m["cityWallS"] = fmt(cp["city_wall_s"].iloc[0], 0)
    m["cityWorkers"] = str(int(cp["workers"].iloc[0]))
    m["cityPlanMaxS"] = fmt(cp["plan_s"].max(), 2)
    m["cityNodesMax"] = f"{cp['nodes'].max():,}"
    m["cityTrees"] = f"{cp['near_road_trees'].sum():,}"

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("% generated by scripts/paper_numbers.py -- do not edit\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(config.ROOT)} ({len(m)} numbers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
