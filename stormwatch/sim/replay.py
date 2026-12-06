"""Storm replay simulator (SPEC 7, I9): fall sampling, crews, metrics.

Problem: compare planners on what happens in a storm, not on their own objective.

Idea: a planner's routes give each inspected tree an arrival time. During the storm
(SYNTHETIC storms: falls happen in hours >= the lead time), a tree inspected before the
storm has its fall probability cut by rho.
  Monte Carlo mode: draw falls from q (and (1 - rho) q for inspected trees), N draws.
  Historical mode: the storm's recorded falls (synth_falls); an inspected tree that fell
  is prevented with probability rho.
Metrics per planner:
  harm captured   = 1 - E[harm | plan] / E[harm | no plan], harm = sum of W over blocked
                    segments (exact product model in expectation, plus Monte Carlo);
  trees reached   = inspected trees that would have fallen (historical) / all that fell;
  access minutes  = rise in mean home -> hospital time when fallen trees block their edges
                    (cascade update, graph/cascade.py), in minutes.

Time: O(draws x n) sampling + one cascade update per draw for access. Space: O(n).
"""

from __future__ import annotations

import numpy as np

from stormwatch import config
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import exact_harm
from stormwatch.plan.routes import Solution


def sample_falls(q: np.ndarray, inspected: np.ndarray, rng: np.random.Generator,
                 draws: int) -> np.ndarray:
    """(draws, n) bool fall indicators under the inspection effect."""
    p = np.where(inspected, (1 - config.RHO) * q, q)
    return rng.random((draws, len(q))) < p


def segment_harm(falls: np.ndarray, seg: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per draw: sum of W over segments with at least one fallen tree."""
    out = np.zeros(falls.shape[0])
    for d in range(falls.shape[0]):
        out[d] = weight[np.unique(seg[falls[d]])].sum()
    return out


def evaluate(inst: Instance, sol: Solution, rng: np.random.Generator, draws: int = 200,
             fell: np.ndarray | None = None, access=None) -> dict:
    """Replay metrics for one plan. fell: historical fall indicator per candidate.
    access: optional (HospitalAccess factory, tree -> edge id) to compute access minutes."""
    insp = np.zeros(inst.n, dtype=bool)
    insp[[i for r in sol.routes for i in r]] = True
    base = exact_harm(inst.q, inst.seg, inst.weight, [])
    after = exact_harm(inst.q, inst.seg, inst.weight, np.flatnonzero(insp))
    u = rng.random((draws, inst.n))  # common random numbers: same storm with/without plan
    mc = segment_harm(u < np.where(insp, (1 - config.RHO) * inst.q, inst.q), inst.seg,
                      inst.weight)
    mc0 = segment_harm(u < inst.q, inst.seg, inst.weight)
    out = {"inspected": int(insp.sum()),
           "harm_captured_exact": 1 - after / base if base > 0 else 0.0,
           "harm_captured_mc": 1 - mc.mean() / mc0.mean() if mc0.mean() > 0 else 0.0}
    if fell is not None:
        fell = np.asarray(fell, dtype=bool)
        prevented = fell & insp & (rng.random(inst.n) < config.RHO)
        out["falls"] = int(fell.sum())
        out["trees_reached"] = float((fell & insp).sum() / max(fell.sum(), 1))
        out["falls_prevented"] = int(prevented.sum())
        if access is not None:
            make, edge_of = access
            acc = make()
            before = acc.access().copy()
            blocked = {edge_of[i] for i in np.flatnonzero(fell & ~prevented)}
            if blocked:
                acc.block_edges(blocked)
            a = acc.access()
            ok = np.isfinite(before) & np.isfinite(a)
            out["access_min_lost"] = float((a[ok] - before[ok]).mean() / 60.0)
            out["nodes_cut_off"] = int((np.isfinite(before) & ~np.isfinite(a)).sum())
    return out
