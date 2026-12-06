"""Harm objective: concave segment-coverage surrogate and the exact product model (SPEC 5.5).

Problem: value a set S of inspected trees by the expected harm it prevents, in a form the
planner can update in O(1) per move.

Idea: q_i = p_i * block_i is the chance tree i falls and blocks its road segment seg(i);
an inspection cuts it by rho. The surrogate
    F(S) = sum_j W_j (1 - exp(-lambda * sum_{i in S, seg(i) = j} rho q_i))
is a concave function of a non-negative modular function on each segment, summed over
segments, hence monotone submodular (proof in the report). We cache s_j = sum of rho q_i
over chosen trees per segment, so the gain of adding / removing one tree is
W_j (exp(-lambda s_j) - exp(-lambda (s_j +/- rho q_i))): O(1).
"modular" mode, F(S) = sum W_seg(i) rho q_i, is the linear objective the ILP optimises.
The exact model harm_j = W_j (1 - prod_i (1 - q_i)) gives a SUPERMODULAR prevented-harm
function (fixing one tree makes fixing its neighbour worth more), so greedy guarantees
fail there; supermodular_counterexample() exhibits it with 3 trees.

Time: O(1) per gain / add / remove; O(|S|) to evaluate from scratch. Space: O(n + segments).
"""

from __future__ import annotations

import numpy as np

from stormwatch import config


class Objective:
    """Incremental F(S) with cached segment sums. Items are indices 0..n-1."""

    def __init__(self, q: np.ndarray, seg: np.ndarray, weight: np.ndarray,
                 rho: float = config.RHO, lam: float = config.LAMBDA, mode: str = "concave"):
        if mode not in ("concave", "modular"):
            raise ValueError("mode must be 'concave' or 'modular'")
        self.q = np.asarray(q, dtype=float)
        if np.any(self.q < 0):
            raise ValueError("q must be non-negative")
        self.seg = np.asarray(seg, dtype=np.int64)
        self.weight = np.asarray(weight, dtype=float)  # per segment id
        self.rho, self.lam, self.mode = rho, lam, mode
        self.s = np.zeros(len(self.weight))
        self.value = 0.0

    def _seg_value(self, j: int, s: float) -> float:
        if self.mode == "modular":
            return self.weight[j] * s
        return self.weight[j] * (1.0 - np.exp(-self.lam * s))

    def gain(self, i: int) -> float:
        j = self.seg[i]
        return self._seg_value(j, self.s[j] + self.rho * self.q[i]) - self._seg_value(j, self.s[j])

    def loss(self, i: int) -> float:
        """Value lost if chosen item i is removed."""
        j = self.seg[i]
        return self._seg_value(j, self.s[j]) - self._seg_value(j, max(0.0, self.s[j] -
                                                                       self.rho * self.q[i]))

    def add(self, i: int) -> float:
        g = self.gain(i)
        self.s[self.seg[i]] += self.rho * self.q[i]
        self.value += g
        return g

    def remove(self, i: int) -> float:
        lo = self.loss(i)
        j = self.seg[i]
        self.s[j] = max(0.0, self.s[j] - self.rho * self.q[i])
        self.value -= lo
        return lo

    def evaluate(self, chosen) -> float:
        """F(S) from scratch (does not touch the cache)."""
        s = np.zeros(len(self.weight))
        np.add.at(s, self.seg[list(chosen)], self.rho * self.q[list(chosen)])
        return float(sum(self._seg_value(j, s[j]) for j in np.flatnonzero(s)))

    def reset(self, chosen=()) -> None:
        self.s[:] = 0.0
        self.value = 0.0
        for i in chosen:
            self.add(i)


def exact_harm(q: np.ndarray, seg: np.ndarray, weight: np.ndarray, inspected,
               rho: float = config.RHO) -> float:
    """Expected harm under the product model after inspecting `inspected`:
    sum_j W_j (1 - prod_{i in seg j} (1 - q_i')), q_i' = (1 - rho) q_i if inspected."""
    q = np.asarray(q, dtype=float).copy()
    idx = list(inspected)
    q[idx] *= 1.0 - rho
    log_survive = np.zeros(len(weight))
    np.add.at(log_survive, np.asarray(seg), np.log1p(-np.clip(q, 0, 1 - 1e-12)))
    return float((np.asarray(weight) * (1.0 - np.exp(log_survive))).sum())


def exact_prevented(q, seg, weight, inspected, rho: float = config.RHO) -> float:
    """Harm prevented by inspecting `inspected` under the exact product model."""
    return exact_harm(q, seg, weight, [], rho) - exact_harm(q, seg, weight, inspected, rho)


def supermodular_counterexample() -> dict[str, float]:
    """3 trees on one segment (q = 0.9 each, rho = 1): the gain of fixing tree 2 grows
    with what is already fixed, the opposite of diminishing returns."""
    q, seg, w = np.array([0.9, 0.9, 0.9]), np.zeros(3, dtype=int), np.array([1.0])
    g_empty = exact_prevented(q, seg, w, [2], rho=1.0)
    g_after_0 = exact_prevented(q, seg, w, [0, 2], rho=1.0) - exact_prevented(q, seg, w, [0],
                                                                              rho=1.0)
    g_after_01 = exact_prevented(q, seg, w, [0, 1, 2], rho=1.0) - exact_prevented(
        q, seg, w, [0, 1], rho=1.0)
    return {"gain_given_empty": g_empty, "gain_given_{0}": g_after_0,
            "gain_given_{0,1}": g_after_01}
