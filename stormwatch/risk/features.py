"""Per-tree, per-hour features for the fall model (SPEC 6.1).

Problem: one feature row per (tree, hour) from the census, the storm weather and
complaint signals, with no information the system would not have in real time.

Idea: static columns (species brittleness class from risk/species_brittleness.csv,
height, distance to road, data-quality flag) are joined to the hourly weather (gust,
sustained wind, 1 h rain, cumulative 72 h rain). gust_excess = gust - g_species is the
physics-style driver. Complaint-cluster weight and hazard flags default to 0 when absent.

Time: O(T H) rows for T trees and H hours. Space: O(T H).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stormwatch import config

BRITTLENESS_FILE = Path(__file__).with_name("species_brittleness.csv")
DEFAULT_BRITTLENESS = 1  # species missing from the table: middle class
FEATURES = ["brittleness", "gust_ms", "wind_ms", "rain_mm", "rain72_mm", "gust_excess",
            "height_m", "snap_dist_m", "dq_flag", "cluster_signal", "hazard_flag"]
MONOTONE = {"gust_ms": 1, "wind_ms": 1, "rain_mm": 1, "rain72_mm": 1, "gust_excess": 1}


def brittleness_table() -> dict[str, int]:
    t = pd.read_csv(BRITTLENESS_FILE)
    return {str(s).lower(): int(b) for s, b in zip(t["scientific"], t["brittleness"])}


def brittleness_class(species: pd.Series) -> np.ndarray:
    """0 sturdy, 1 medium, 2 brittle; DEFAULT_BRITTLENESS for unknown species."""
    table = brittleness_table()
    return np.array([table.get(str(s).lower(), DEFAULT_BRITTLENESS) for s in species.fillna("")],
                    dtype=np.int64)


def static_features(trees: pd.DataFrame) -> pd.DataFrame:
    """One row per tree: tree_id + static model inputs."""
    h = trees["height_m"].astype(float) if "height_m" in trees else pd.Series(np.nan, trees.index)
    out = pd.DataFrame({
        "tree_id": trees["tree_id"].to_numpy(),
        "brittleness": brittleness_class(trees["species_clean"]),
        "height_m": h.fillna(config.DEFAULT_TREE_HEIGHT_M).to_numpy(),
        "snap_dist_m": trees["snap_dist_m"].astype(float).fillna(config.SNAP_MAX_DIST_M).to_numpy(),
        "dq_flag": trees["dq_flag"].astype(float).fillna(0).to_numpy() if "dq_flag" in trees
        else 0.0,
    })
    out["g_species"] = out["brittleness"].map(config.BRITTLENESS_GUST_MS)
    return out


def hourly_features(static: pd.DataFrame, weather: pd.DataFrame,
                    signals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cross join static x weather hours. weather: storm_id, hour, gust_ms, wind_ms, rain_mm,
    rain72_mm. signals (optional): tree_id, cluster_signal, hazard_flag."""
    df = static.merge(weather, how="cross")
    df["gust_excess"] = df["gust_ms"] - df["g_species"]
    if signals is not None and len(signals):
        df = df.merge(signals, on="tree_id", how="left")
    for col in ("cluster_signal", "hazard_flag"):
        df[col] = df[col].fillna(0.0) if col in df else 0.0
    return df


def label_falls(rows: pd.DataFrame, falls: pd.DataFrame) -> pd.DataFrame:
    """Add `fell` (fell in this hour) and drop hours after a tree has already fallen."""
    f = falls.rename(columns={"hour": "fall_hour"})
    df = rows.merge(f, on=["storm_id", "tree_id"], how="left")
    fh = df["fall_hour"].fillna(np.inf)
    df = df[df["hour"] <= fh].copy()
    df["fell"] = (df["hour"] == df["fall_hour"]).astype(int)
    return df.drop(columns="fall_hour").reset_index(drop=True)
