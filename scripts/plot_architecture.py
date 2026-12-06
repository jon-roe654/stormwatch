"""Architecture figure for the paper: data sources -> algorithm cores -> API -> users.

Problem: the paper needs one picture of how the pieces connect. Idea: draw labelled boxes
and arrows with matplotlib (no data involved, so nothing can be fabricated).
Time and space: O(boxes). Writes report/figures/architecture.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from stormwatch import config

OUT = config.ROOT / "report" / "figures" / "architecture.png"

# (column x, row y, label); columns are pipeline stages.
BOXES = {
    "osm": (0, 3, "OSM roads\n(OSMnx)"),
    "census": (0, 2, "BBMP tree\ncensus"),
    "meteo": (0, 1, "Open-Meteo\ngusts"),
    "text": (0, 0, "Citizen\nreports"),
    "graph": (1, 3, "Graph core\nDijkstra, ALT, cuts"),
    "risk": (1, 2, "Risk + conformal\nabstention"),
    "storm": (1, 1, "synth_ storms\n(labelled)"),
    "strings": (1, 0, "Resolver\nAho-Corasick, BK"),
    "plan": (2, 2, "Planner\ngreedy, ALNS, ILP"),
    "replan": (2, 0, "Re-plan\nheaps, cascade"),
    "api": (3, 1.5, "FastAPI"),
    "dash": (4, 2.2, "Control-room\ndashboard"),
    "crew": (4, 0.8, "Crew phone\nview"),
}
EDGES = [("osm", "graph"), ("census", "risk"), ("meteo", "storm"), ("text", "strings"),
         ("graph", "plan"), ("risk", "plan"), ("storm", "risk"), ("strings", "replan"),
         ("plan", "api"), ("replan", "api"), ("api", "dash"), ("api", "crew"),
         ("crew", "replan")]
W, H, DX = 1.15, 0.62, 1.45


def main() -> int:
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for x, y, label in BOXES.values():
        ax.add_patch(FancyBboxPatch((x * DX - W / 2, y - H / 2), W, H,
                                    boxstyle="round,pad=0.02", fc="#eef3fb", ec="#33557a"))
        ax.text(x * DX, y, label, ha="center", va="center", fontsize=7)
    for a, b in EDGES:
        (xa, ya, _), (xb, yb, _) = BOXES[a], BOXES[b]
        back = xb < xa
        start = (xa * DX - W / 2, ya) if back else (xa * DX + W / 2, ya)
        end = (xb * DX + W / 2, yb) if back else (xb * DX - W / 2, yb)
        if xa == xb:
            s = 1 if yb > ya else -1
            start, end = (xa * DX, ya + s * H / 2), (xb * DX, yb - s * H / 2)
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": "#33557a",
                                                "lw": 0.8, "connectionstyle": "arc3,rad=0.15"
                                                if back else "arc3"})
    ax.set_xlim(-0.75, 4 * DX + 0.75)
    ax.set_ylim(-0.5, 3.5)
    ax.axis("off")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
