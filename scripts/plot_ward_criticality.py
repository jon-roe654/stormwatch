"""Ward criticality map -> report/figures/ward_criticality.png.

Roads coloured by min-cut criticality c_e (saturation + 1 on the min cut), min-cut edges
drawn thick, hospital nodes marked, and trees sized/coloured by impact w_i.
Needs data/processed/edge_criticality.parquet (python -m stormwatch.graph.impact).
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection

from stormwatch import config


def main() -> int:
    p = config.DATA_PROCESSED
    try:
        edges = pd.read_parquet(p / "edges.parquet").merge(
            pd.read_parquet(p / "edge_criticality.parquet"), on="edge_id")
        nodes, trees = pd.read_parquet(p / "nodes.parquet"), pd.read_parquet(p / "trees.parquet")
    except FileNotFoundError:
        print("run `make data` and `make impact` first", file=sys.stderr)
        return 1
    edges = edges.sort_values("criticality")
    segs = [[(c[0], c[1]) for c in coords] for coords in edges["coords"]]
    cut = edges["on_min_cut"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 9))
    lc = LineCollection(segs, array=edges["criticality"].to_numpy(), cmap="magma_r",
                        norm=plt.Normalize(0, 2), linewidths=[2.8 if c else 0.8 for c in cut])
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, shrink=0.7, label="edge criticality c_e (saturation + 1 if on min cut)")
    hit = trees["impact_w"] > 0
    ax.scatter(trees.loc[hit, "lon"], trees.loc[hit, "lat"], s=4 + 10 * trees.loc[hit, "impact_w"],
               c="tab:green", alpha=0.6, label=f"trees with impact > 0 ({hit.sum():,})", zorder=3)
    hosp = nodes[nodes["is_hospital"]]
    ax.scatter(hosp["lon"], hosp["lat"], marker="P", s=90, c="tab:blue", edgecolor="white",
               label=f"hospital nodes ({len(hosp)})", zorder=4)
    ax.plot([], [], color="black", lw=2.8, label=f"min-cut edges ({int(cut.sum())})")
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(f"Min-cut road criticality — {config.DEV_WARD}"
                 + (f"\n(tree heights assumed {config.DEFAULT_TREE_HEIGHT_M:.0f} m: none in census)"
                    if trees["height_assumed"].all() else ""))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(loc="upper right", fontsize=8)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES / "ward_criticality.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
