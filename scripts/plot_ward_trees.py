"""Plot the dev ward's trees over its road network -> report/figures/ward_trees.png."""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from stormwatch import config


def main() -> int:
    tpath = config.DATA_PROCESSED / "trees.parquet"
    epath = config.DATA_PROCESSED / "edges.parquet"
    if not tpath.exists():
        print("data/processed/trees.parquet not found; run `make data` first.", file=sys.stderr)
        return 1
    trees = pd.read_parquet(tpath)
    fig, ax = plt.subplots(figsize=(9, 9))
    if epath.exists():
        for coords in pd.read_parquet(epath, columns=["coords"])["coords"]:
            xs, ys = zip(*[(c[0], c[1]) for c in coords])
            ax.plot(xs, ys, color="0.75", lw=0.5, zorder=1)
    near = trees["near_road"].astype(bool)
    ax.scatter(trees.loc[near, "lon"], trees.loc[near, "lat"], s=2, c="tab:green",
               label=f"within {config.SNAP_MAX_DIST_M:.0f} m of road ({near.sum():,})", zorder=2)
    ax.scatter(trees.loc[~near, "lon"], trees.loc[~near, "lat"], s=2, c="tab:orange",
               label=f"off-road, impact 0 ({(~near).sum():,})", zorder=2)
    title = config.DEV_WARD if config.DEV_MODE else "Bengaluru"
    ax.set_title(f"Census trees — {title}")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=4)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES / "ward_trees.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
