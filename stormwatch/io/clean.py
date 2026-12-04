"""Census cleaning, SPEC section 4 steps 1-4.

1. Drop duplicate points within config.DEDUP_RADIUS_M that have the same species.
2. Normalise species names by edit distance against a canonical species list.
3. Snap each tree to its nearest road edge (spatial/snap.py); trees farther than
   config.SNAP_MAX_DIST_M get impact 0.
4. Assign ward by point-in-polygon on ward boundaries (if a boundary file is present).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.spatial.geometry import assign_polygons
from stormwatch.spatial.kdtree import KDTree
from stormwatch.spatial.snap import snap_to_edges
from stormwatch.strings.edit_distance import closest

SPECIES_FILE = Path(__file__).with_name("species_canonical.csv")


# ------------------------------------------------------------------ step 1
def _species_key(s: object) -> str:
    return re.sub(r"[^a-z]+", " ", str(s).lower()).strip() if isinstance(s, str) else ""


def drop_duplicates(df: pd.DataFrame, radius_m: float = config.DEDUP_RADIUS_M) -> pd.DataFrame:
    """Keep the first of any group of trees within radius_m that share a species."""
    if len(df) == 0:
        return df.copy()
    x, y = to_utm(df["lon"].values, df["lat"].values)
    tree = KDTree(np.column_stack([x, y]))
    keys = [_species_key(s) for s in df["species_raw"]]
    drop = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if drop[i]:
            continue
        for j in tree.query_radius((x[i], y[i]), radius_m):
            if j > i and keys[j] == keys[i]:
                drop[j] = True
    return df.loc[~drop].reset_index(drop=True)


# ------------------------------------------------------------------ step 2
def load_species_vocab(path: Path = SPECIES_FILE) -> dict[str, str]:
    """Map of normalised name (scientific or common) -> canonical scientific name."""
    vocab: dict[str, str] = {}
    table = pd.read_csv(path)
    for sci, common in zip(table["scientific"], table["common"]):
        vocab[_species_key(sci)] = sci
        vocab.setdefault(_species_key(common), sci)
    return vocab


def _binomial(key: str) -> str | None:
    """'pongamia pinnata l pierre' -> 'pongamia pinnata' (genus + epithet, authors dropped)."""
    toks = key.split()
    return " ".join(toks[:2]) if len(toks) >= 2 and len(toks[1]) > 2 else None


def _resolve_species(key: str, vocab: dict[str, str], words: list[str], max_edit: int):
    if not key or key in config.UNKNOWN_SPECIES:
        return None, -1, False
    binom = _binomial(key)
    for cand in ([binom] if binom else []) + [key]:
        best, d = closest(cand, words, max_edit)
        if best is not None:
            return vocab[best], d, True
    if binom:  # a scientific name not in the curated list: keep the census's own binomial
        return binom.capitalize(), -1, False
    return None, -1, False


def normalise_species(
    raw: pd.Series, vocab: dict[str, str], max_edit: int = config.SPECIES_MAX_EDIT
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(species_clean, edit distance, in_list) per tree.

    Census names carry botanical authors ("Pongamia Pinnata (L.) Pierre"), so the
    genus + epithet is matched first, then the whole string (catches common names).
    Unmatched binomials are kept as-is (in_list False); "Others" and blanks become None.
    """
    words = list(vocab)
    cache: dict[str, tuple[str | None, int, bool]] = {}
    out = []
    for s in raw:
        key = _species_key(s)
        if key not in cache:
            cache[key] = _resolve_species(key, vocab, words, max_edit)
        out.append(cache[key])
    clean, dist, listed = zip(*out) if out else ((), (), ())
    idx = raw.index
    return (pd.Series(clean, index=idx, dtype=object), pd.Series(dist, index=idx, dtype=int),
            pd.Series(listed, index=idx, dtype=bool))


def drop_test_records(df: pd.DataFrame, marker: str = config.CENSUS_TEST_ID_MARKER) -> pd.DataFrame:
    """Remove census rows whose ID marks them as system load-test entries."""
    ids = df["census_id"].fillna("").astype(str)
    return df.loc[~ids.str.contains(marker, case=False, regex=False)].reset_index(drop=True)


# ------------------------------------------------------------------ step 3
# Snapping lives in stormwatch/spatial/snap.py (shared with the graph layer).


# ------------------------------------------------------------------ step 4
def assign_wards(df: pd.DataFrame, wards: list) -> pd.DataFrame:
    """Overwrite `ward` by point-in-polygon; keep the census value in ward_census."""
    out = df.copy()
    out["ward_census"] = out["ward"]
    if wards:
        hit = assign_polygons(out["lon"].to_numpy(), out["lat"].to_numpy(), wards)
        out["ward"] = [h if h is not None else c for h, c in zip(hit, out["ward_census"])]
    return out


# ------------------------------------------------------------------ pipeline
def clean_census(df: pd.DataFrame, edges: pd.DataFrame, wards: list) -> pd.DataFrame:
    """Run steps 1-4 and add the impact / quality columns used by later phases."""
    df = drop_duplicates(drop_test_records(df))
    df["species_clean"], df["species_edit_dist"], df["species_in_list"] = normalise_species(
        df["species_raw"], load_species_vocab()
    )
    df = snap_to_edges(df, edges)
    df = assign_wards(df, wards)
    # impact_w is computed in Phase 3 (SPEC 5.2); trees off the road network get 0 now.
    df["impact_w"] = np.where(df["near_road"], np.nan, 0.0)
    df["p_base"] = np.nan  # Phase 5
    # Data-quality flag (abstention rule 4, SPEC 6.4): species unknown and girth missing.
    df["dq_flag"] = df["species_clean"].isna() & df["girth_cm"].isna()
    return df
