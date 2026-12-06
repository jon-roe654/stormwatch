"""Dev-ward planning instance for one (SYNTHETIC) storm.

Problem: experiments, the simulator and the API all need "this ward, this storm" as an
Instance. Idea: p_i = P(fall during storm) from saved out-of-sample predictions
(risk/pipeline.py); the travel matrix from the fire-station depot is computed once and
cached per deadline.
Time: one bounded Dijkstra per candidate on first use. Space: O(n^2).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.plan.instance import Instance, build_instance
from stormwatch.risk.fall_model import storm_probability
from stormwatch.risk.pipeline import load_risk


@lru_cache(maxsize=1)
def ward_tables() -> dict[str, pd.DataFrame]:
    p = config.DATA_PROCESSED
    out = {n: pd.read_parquet(p / f"{n}.parquet")
           for n in ("trees", "nodes", "edges", "pois", "edge_criticality")}
    trees = out["trees"][out["trees"]["near_road"].astype(bool)]
    out["meta"] = pd.DataFrame({"near_road_total": [len(trees)]})
    if len(trees) > config.PLAN_MAX_CANDIDATES:  # big wards: keep the trees that matter most
        score = trees["p_base"].astype(float) * trees["impact_w"].astype(float)
        trees = trees.loc[score.nlargest(config.PLAN_MAX_CANDIDATES).index].sort_index()
    out["trees"] = trees.reset_index(drop=True)
    return out


def storm_p(storm_id: int, model: str = "gbm_isotonic") -> pd.Series:
    r = load_risk()
    g = r[r["storm_id"] == storm_id]
    return storm_probability(g, g[f"p_{model}"].to_numpy())


@lru_cache(maxsize=4)
def _base(deadline: float) -> Instance:
    t = ward_tables()
    return build_instance(t["trees"], t["nodes"], t["edges"], np.ones(len(t["trees"])),
                          t["edge_criticality"], t["pois"], deadline=deadline)


def ward_instance(storm_id: int, n_crews: int = config.N_CREWS,
                  deadline: float = config.STORM_LEAD_S, weight: np.ndarray | None = None,
                  ) -> Instance:
    """Full-ward instance; `weight` overrides the per-segment W (E4 ablation)."""
    t, base = ward_tables(), _base(deadline)
    p = storm_p(storm_id).reindex(t["trees"]["tree_id"]).fillna(0.0).to_numpy()
    block = t["trees"]["block"].astype(float).fillna(0.0).to_numpy()
    w = base.weight if weight is None else weight
    return Instance(base.tree_ids, p * block, base.seg, w, base.travel, n_crews, deadline)
