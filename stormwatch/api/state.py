"""Shared API state: data tables, resolver, current storm risk, plans (SPEC 7).

Loaded lazily once per process. The "current storm" is a SYNTHETIC storm from
data/processed/synth_* (no real storm feed exists yet); risk is the out-of-sample
calibrated model's storm-level fall probability.
"""

from __future__ import annotations

import itertools
from functools import cached_property

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.api import views
from stormwatch.plan.instance import Instance
from stormwatch.plan.routes import Solution
from stormwatch.plan.ward import storm_p, ward_instance, ward_tables
from stormwatch.risk.abstain import SplitConformal, abstain
from stormwatch.risk.dawid_skene import dawid_skene
from stormwatch.strings.gazetteer import build_gazetteer
from stormwatch.strings.resolver import Resolver


class AppState:
    def __init__(self, storm_id: int = 0) -> None:
        self.storm_id = storm_id
        self.plans: dict[int, dict] = {}
        self.complaints: list[dict] = []
        self._ids = itertools.count(1)
        self.blocked_edges: set[int] = set()
        self.done: set[int] = set()  # tree ids crews have inspected
        self.fallen: set[int] = set()  # tree ids reported fallen

    def set_storm(self, storm_id: int) -> None:
        """Switch the active storm: recompute risk, drop plans and complaints."""
        self.storm_id = storm_id
        self.__dict__.pop("tree_table", None)
        self.plans.clear()
        self.complaints.clear()
        self.blocked_edges.clear()
        self.done.clear()
        self.fallen.clear()

    @cached_property
    def tables(self) -> dict[str, pd.DataFrame]:
        return ward_tables()

    @cached_property
    def resolver(self) -> Resolver:
        t = self.tables
        wards = pd.read_parquet(config.DATA_PROCESSED / "wards.parquet")["ward"].tolist()
        return Resolver(build_gazetteer(t["edges"], t["pois"], wards), t["trees"], t["edges"])

    @cached_property
    def tree_table(self) -> pd.DataFrame:
        """Trees with p (storm fall probability), w (impact), expected harm, abstain flag."""
        t = self.tables["trees"].copy()
        p = storm_p(self.storm_id).reindex(t["tree_id"]).fillna(0.0).to_numpy()
        falls = pd.read_parquet(config.DATA_PROCESSED / "synth_falls.parquet")
        cal_p, cal_y = [], []  # calibrate on every OTHER storm (leave-one-storm-out)
        for s in range(config.SYNTH_N_STORMS):
            if s != self.storm_id:
                cal_p.append(storm_p(s).reindex(t["tree_id"]).fillna(0.0).to_numpy())
                cal_y.append(t["tree_id"].isin(falls.loc[falls["storm_id"] == s, "tree_id"]))
        sets = SplitConformal().fit(np.concatenate(cal_p), np.concatenate(cal_y)).sets(p)
        ratings = pd.read_parquet(config.DATA_PROCESSED / "synth_ratings.parquet")
        ds = dawid_skene(ratings)
        ent = pd.Series(ds.entropy(), index=ds.tree_ids)
        ab = abstain(t["tree_id"].to_numpy(), sets, ent,
                     dq_flag=t.set_index("tree_id")["dq_flag"])
        t["p"] = p
        t["w"] = t["impact_w"].astype(float)
        t["harm"] = t["p"] * t["w"]
        t["abstain"] = ab["abstain"].to_numpy()
        t["abstain_reason"] = ab["reason"].to_numpy()
        t["screened_in"] = ab["screened_in"].to_numpy()
        t["ds_class"] = pd.Series(ds.posterior.argmax(1) + 1, index=ds.tree_ids).reindex(
            t["tree_id"]).to_numpy()
        return t

    def instance(self, crews: int, lead_s: float) -> Instance:
        inst = ward_instance(self.storm_id, n_crews=crews, deadline=lead_s)
        gone = self.tables["trees"]["tree_id"].isin(self.done | self.fallen).to_numpy()
        # uncertain (abstained) trees stay in the plan: skipping them in a severe storm
        # drops most of the risk. They are flagged for an arborist instead.
        inst.q = np.where(~gone, inst.q, 0.0)
        return inst

    def store_plan(self, inst: Instance, sol: Solution, solver: str, secs: float,
                   gap: float | None = None) -> int:
        pid = next(self._ids)
        self.plans[pid] = {"inst": inst, "sol": sol, "solver": solver, "seconds": secs,
                           "gap": gap}
        return pid

    def plan_json(self, pid: int) -> dict:
        rec = self.plans[pid]
        inst, sol = rec["inst"], rec["sol"]
        t = self.tables["trees"]
        routes = []
        picked = [i for r in sol.routes for i in r]
        for k, r in enumerate(sol.routes):
            stops = []
            sol.obj.reset([])
            for i, eta in zip(r, sol.arrivals(k)):
                g = sol.obj.add(i)
                row = t.iloc[i]
                stops.append({"tree_id": int(row["tree_id"]), "lon": float(row["lon"]),
                              "lat": float(row["lat"]), "eta_min": round(eta / 60, 1),
                              "p": round(float(inst.q[i]), 4), "w": round(float(
                                  inst.weight[inst.seg[i]]), 3), "marginal_gain": round(g, 5),
                              "species": str(row["species_clean"]), "done": False,
                              **views.stop_details(i, float(inst.q[i]))})
            routes.append({"crew": k + 1, "stops": stops, "end_min": round(sol.end[k] / 60, 1),
                           "path": views.route_path(list(r))})
        sol.obj.reset([i for r in sol.routes for i in r])
        return {"plan_id": pid, "solver": rec["solver"], "objective": round(sol.value, 5),
                "seconds": round(rec["seconds"], 3), "gap": rec["gap"], "routes": routes,
                "storm_id": self.storm_id, "deadline_min": round(inst.deadline / 60),
                "coverage": round(views.coverage(inst.q, inst.seg, inst.weight, picked), 4),
                "expected_blockages": round(float(inst.q.sum()), 2),
                "done": sorted(self.done), "fallen": sorted(self.fallen)}


STATE = AppState()
