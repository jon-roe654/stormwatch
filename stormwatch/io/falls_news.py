"""Real reported tree falls (news / civic reports) -> fall_event rows (SPEC schema.sql).

Problem: every storm in the experiments is SYNTHETIC; the only way to check the planner
against reality is a list of real reported falls. Those come as text ("tree fell on 9th
Main near Jayadeva hospital"), not coordinates.

Idea: read data/raw/falls_news.csv (columns date, location_text, source_url; optional
lat, lon when the report has a pin), resolve each location with the same Resolver the
complaint pipeline uses (Aho-Corasick gazetteer + fuzzy repair + tree posterior), and keep
the dispatch point, the matched tree when the resolver is confident, and the source URL.
The file is supplied by a person; this module never creates fall events. When the file is
missing it does nothing.

Time: O(R x resolve) for R reports. Space: O(R).
Writes data/processed/fall_events.parquet with the fall_event columns
(ts, lon, lat, matched_tree_id, source_url) plus location_text, confidence, needs_review.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_lonlat

RAW_FILE = config.DATA_RAW / "falls_news.csv"
OUT_FILE = "fall_events.parquet"
REQUIRED = ("date", "location_text", "source_url")


def load_reports(path: Path = RAW_FILE) -> pd.DataFrame | None:
    """The reports table, or None when the file does not exist."""
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return df


def resolve_reports(reports: pd.DataFrame, resolver) -> pd.DataFrame:
    """One fall_event row per report (resolver: strings.resolver.Resolver)."""
    rows = []
    has_pin = {"lat", "lon"} <= set(reports.columns)
    for r in reports.itertuples(index=False):
        gps = None
        if has_pin and pd.notna(r.lat) and pd.notna(r.lon):
            gps = (float(r.lon), float(r.lat))
        res = resolver.resolve(str(r.location_text), gps)
        lon = lat = np.nan
        if res.location is not None:
            lo, la = to_lonlat(np.array([res.location[0]]), np.array([res.location[1]]))
            lon, lat = float(lo[0]), float(la[0])
        rows.append({"ts": pd.to_datetime(r.date, errors="coerce"), "lon": lon, "lat": lat,
                     "matched_tree_id": None if res.needs_review else res.tree_id,
                     "source_url": str(r.source_url), "location_text": str(r.location_text),
                     "confidence": float(res.confidence), "needs_review": bool(res.needs_review)})
    return pd.DataFrame(rows)


def main() -> int:
    reports = load_reports()
    if reports is None:
        print(f"no {RAW_FILE.name} in data/raw: skipping real fall events (none are invented)")
        return 0
    from stormwatch.plan.ward import ward_tables
    from stormwatch.strings.gazetteer import build_gazetteer
    from stormwatch.strings.resolver import Resolver

    t = ward_tables()
    wards = pd.read_parquet(config.DATA_PROCESSED / "wards.parquet")["ward"].tolist()
    resolver = Resolver(build_gazetteer(t["edges"], t["pois"], wards), t["trees"], t["edges"])
    events = resolve_reports(reports, resolver)
    events.to_parquet(config.DATA_PROCESSED / OUT_FILE, index=False)
    print(f"wrote data/processed/{OUT_FILE}: {len(events)} reports, "
          f"{events['matched_tree_id'].notna().sum()} matched to a tree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
