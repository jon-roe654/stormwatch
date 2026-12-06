"""Baseline planners B0-B3 (SPEC 8): what a city might do without the optimiser.

Problem: reference policies for the experiments, sharing the same crews and deadline.

Idea: each baseline fixes a visiting ORDER of candidates; crews then take trees in that
order, each tree going to the crew that can reach it soonest (if it still meets the
deadline) - nearest-neighbour style dispatch.
  B0 FIFO: complaint arrival order (trees without complaints come after, by tree id).
  B1 Random: a random order.
  B2 Risk-greedy: highest p_i first, no impact term.
  B3 Impact-greedy: highest p_i * w_i (modular, no submodularity, no travel cost).
B2 uses nearest-neighbour routing: each crew repeatedly takes, among the top-ranked
remaining trees, the closest one.

Time: O(n K) dispatch (O(n^2) for B2's nearest-neighbour step). Space: O(n).
"""

from __future__ import annotations

import numpy as np

from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective
from stormwatch.plan.routes import Solution

NN_WINDOW = 10  # B2: choose the nearest among this many top-risk remaining trees


def dispatch(inst: Instance, order: np.ndarray, obj: Objective | None = None) -> Solution:
    """Assign trees in `order` to the crew that reaches them first, appending to its route."""
    obj = obj or Objective(inst.q, inst.seg, inst.weight)
    sol = Solution(inst, obj)
    last = np.zeros(inst.n_crews, dtype=int)  # matrix index of each crew's current position
    for i in order:
        arrive = sol.end + inst.travel[last, i + 1]
        k = int(np.argmin(arrive))
        if arrive[k] + inst.service <= inst.deadline:
            sol.insert(int(i), k, len(sol.routes[k]))
            last[k] = i + 1
    return sol


def fifo(inst: Instance, complaint_order: list[int] | None = None) -> Solution:
    first = list(dict.fromkeys(complaint_order or []))
    rest = [i for i in range(inst.n) if i not in set(first)]
    return dispatch(inst, np.array(first + rest, dtype=int))


def random_order(inst: Instance, seed: int = 0) -> Solution:
    return dispatch(inst, np.random.default_rng(seed).permutation(inst.n))


def risk_greedy(inst: Instance, p: np.ndarray) -> Solution:
    """B2: by risk, nearest-neighbour among the NN_WINDOW riskiest remaining trees."""
    sol = Solution(inst, Objective(inst.q, inst.seg, inst.weight))
    remaining = list(np.argsort(-np.asarray(p), kind="stable"))
    last = np.zeros(inst.n_crews, dtype=int)
    while remaining:
        k = int(np.argmin(sol.end))
        window = remaining[:NN_WINDOW]
        j = min(window, key=lambda i: inst.travel[last[k], i + 1])
        remaining.remove(j)
        if sol.end[k] + inst.travel[last[k], j + 1] + inst.service <= inst.deadline:
            sol.insert(int(j), k, len(sol.routes[k]))
            last[k] = j + 1
        elif all(sol.end[c] + inst.service > inst.deadline for c in range(inst.n_crews)):
            break
    return sol


def impact_greedy(inst: Instance) -> Solution:
    """B3: modular p_i * w_i order (w = segment weight), ignoring travel cost."""
    score = inst.q * inst.weight[inst.seg]
    return dispatch(inst, np.argsort(-score, kind="stable"))
