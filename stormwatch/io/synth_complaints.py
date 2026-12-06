"""SYNTHETIC citizen complaints with ground truth (SPEC 5.3-5.4, experiments E6 / E7).

Problem: no labelled complaint data exists, so the resolver and de-duplication need a
generator whose ground truth (true tree, true incident) is known. Everything this module
writes is synthetic and is saved to data/processed/synth_complaints.parquet.

Idea: pick a real census tree on a named road; an "incident" is that tree in trouble.
Each incident gets 1..SYNTH_MAX_REPORTS reports (geometric), each rendered independently
from English or Kanglish (Kannada-English code-mix) templates using the tree's real street
name, often a real crossing street within SYNTH_CROSS_MAX_M, the species' common name
(with probability SYNTH_P_SPECIES), a size word ("big"/"dodda") only for trees above the
SYNTH_BIG_QUANTILE girth quantile (people call big trees big), a hazard phrase, then corrupted with abbreviations, dropped ordinal suffixes
and keyboard typos. A repeat report is, with probability SYNTH_P_FORWARD, a re-typed
copy of the incident's first report (a forward / copy-paste, corrupted afresh), else an
independent rewrite; synth_is_forward records which. A fraction of reports carry a GPS fix
with Gaussian noise.

Time: O(I R L) for I incidents, R reports, L words. Space: O(I R).
"""

from __future__ import annotations

import string
import sys

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_lonlat, to_utm
from stormwatch.spatial.kdtree import KDTree
from stormwatch.spatial.snap import edge_samples
from stormwatch.strings.gazetteer import common_names

OUT_NAME = "synth_complaints.parquet"
HAZARDS_EN = ("is leaning dangerously", "has a big crack", "branch hanging over the road",
              "roots exposed after rain", "is tilting towards the houses", "is about to fall",
              "has a broken branch", "looks hollow and dead")
HAZARDS_KN = ("tumba leaning aagide", "crack bandide", "branch hanging aagide",
              "roots exposed aagive", "bilo haage ide", "about to fall aagta ide")
TEMPLATES_EN = (
    "{size}{species} tree {hazard} on {street}{cross}. please send someone",
    "Urgent: {size}{species} tree on {street}{cross} {hazard}",
    "There is a {size}{species} tree near {street}{cross} that {hazard}, kindly check",
    "{street}{cross} - {size}tree {hazard}. dangerous for vehicles",
)
TEMPLATES_KN = (
    "sir {street}{cross} hatra {size}{species} mara {hazard}, swalpa bega banni",
    "{street}{cross} alli {size}{species} mara {hazard}",
    "namma {street}{cross} nalli {size}mara {hazard} sir, accident aagbahudu",
)
ABBREV = {"cross": ("crs", "cr", "x"), "road": ("rd",), "main": ("mn", "main"),
          "near": ("nr",), "opposite": ("opp",)}


def _typo(word: str, rng: np.random.Generator) -> str:
    """One random keyboard error: substitute, delete, insert or transpose."""
    i = int(rng.integers(0, len(word)))
    op = rng.integers(0, 4)
    ch = string.ascii_lowercase[int(rng.integers(0, 26))]
    if op == 0:
        return word[:i] + ch + word[i + 1:]
    if op == 1:
        return word[:i] + word[i + 1:]
    if op == 2:
        return word[:i] + ch + word[i:]
    j = min(i + 1, len(word) - 1)
    w = list(word)
    w[i], w[j] = w[j], w[i]
    return "".join(w)


def corrupt(text: str, rng: np.random.Generator) -> tuple[str, int]:
    """Abbreviations, bare ordinals and typos; returns (text, number of typos)."""
    out, n_typos = [], 0
    for w in text.split(" "):
        low = w.lower()
        if low in ABBREV and rng.random() < config.SYNTH_P_ABBREV:
            w = str(rng.choice(ABBREV[low]))
        elif low[:-2].isdigit() and low[-2:] in ("st", "nd", "rd", "th") and rng.random() < 0.3:
            w = low[:-2]  # "4th" -> "4"
        elif w.isalpha() and len(w) >= 5 and rng.random() < config.SYNTH_P_TYPO:
            w = _typo(w, rng)
            n_typos += 1
        out.append(w)
    return " ".join(out), n_typos


def crossing_streets(trees: pd.DataFrame, edges: pd.DataFrame) -> list[list[str]]:
    """For each tree, other street names with a road point within SYNTH_CROSS_MAX_M."""
    pts, owner, _ = edge_samples(edges, config.SNAP_SAMPLE_STEP_M)
    names = edges["name"].fillna("").astype(str).to_numpy()
    kd = KDTree(pts)
    tx, ty = to_utm(trees["lon"].to_numpy(), trees["lat"].to_numpy())
    own = edges.set_index("edge_id")["name"].fillna("").reindex(trees["nearest_edge_id"])
    out = []
    for x, y, mine in zip(tx, ty, own.to_numpy()):
        near = {names[owner[i]] for i in kd.query_radius((x, y), config.SYNTH_CROSS_MAX_M)}
        out.append(sorted(n for n in near if n and n != mine))
    return out


def generate(trees: pd.DataFrame, edges: pd.DataFrame, n_incidents: int,
             seed: int = config.SYNTH_SEED) -> pd.DataFrame:
    """Synthetic complaints with columns synth_* ground truth (see module docstring)."""
    rng = np.random.default_rng(seed)
    street = edges.set_index("edge_id")["name"].fillna("").reindex(trees["nearest_edge_id"])
    ok = (street.to_numpy() != "") & trees["near_road"].astype(bool).to_numpy()
    pool = trees.loc[ok].reset_index(drop=True)
    pool_street = street.to_numpy()[ok]
    if pool.empty:
        raise ValueError("no trees on named roads to build complaints from")
    crosses = crossing_streets(pool, edges)
    common = common_names()
    tx, ty = to_utm(pool["lon"].to_numpy(), pool["lat"].to_numpy())
    girth = pd.to_numeric(pool.get("girth_cm", pd.Series(np.nan, index=pool.index)),
                          errors="coerce")
    big = (girth > girth.quantile(config.SYNTH_BIG_QUANTILE)).to_numpy()
    picks = rng.choice(len(pool), size=min(n_incidents, len(pool)), replace=False)
    rows = []
    for inc, k in enumerate(picks):
        n_rep = min(config.SYNTH_MAX_REPORTS, int(rng.geometric(1 - config.SYNTH_DUP_P)))
        sp = common.get(str(pool.at[k, "species_clean"]).lower(), "")
        base = None
        for rep in range(n_rep):
            forward = rep > 0 and rng.random() < config.SYNTH_P_FORWARD
            kanglish = rng.random() < config.SYNTH_P_KANGLISH
            tmpl = rng.choice(TEMPLATES_KN if kanglish else TEMPLATES_EN)
            cross = ""
            if crosses[k] and rng.random() < config.SYNTH_P_CROSS_STREET:
                cross = f" near {rng.choice(crosses[k])}" if not kanglish else \
                    f" {rng.choice(crosses[k])}"
            hazard = rng.choice(HAZARDS_KN if kanglish else HAZARDS_EN)
            named = bool(sp) and rng.random() < config.SYNTH_P_SPECIES
            size = ""
            if big[k] and rng.random() < config.SYNTH_P_SIZE_WORD:
                size = "dodda " if kanglish else "big "
            text = tmpl.format(size=size, species=sp if named else "", hazard=hazard,
                               street=pool_street[k], cross=cross)
            if forward:
                text, cross, kanglish, named, size = base  # same wording, fresh corruption
            elif rep == 0:
                base = (text, cross, kanglish, named, size)
            text, n_typos = corrupt(" ".join(text.split()), rng)
            lon = lat = np.nan
            if rng.random() < config.SYNTH_P_GPS:
                gx = tx[k] + rng.normal(0, config.SYNTH_GPS_SIGMA_M)
                gy = ty[k] + rng.normal(0, config.SYNTH_GPS_SIGMA_M)
                lo, la = to_lonlat(np.array([gx]), np.array([gy]))
                lon, lat = float(lo[0]), float(la[0])
            rows.append({"complaint_id": len(rows), "text": text, "gps_lon": lon,
                         "gps_lat": lat, "synth_tree_id": int(pool.at[k, "tree_id"]),
                         "synth_incident_id": inc, "synth_lang": "kanglish" if kanglish
                         else "english", "synth_n_typos": n_typos,
                         "synth_has_cross": bool(cross), "synth_is_forward": forward,
                         "synth_named_species": named, "synth_size_word": bool(size),
                         "synth_cross_street": cross.replace(" near ", "").strip(),
                         "synth_report_no": rep})
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # arrival order


def main() -> int:
    p = config.DATA_PROCESSED
    try:
        trees, edges = pd.read_parquet(p / "trees.parquet"), pd.read_parquet(p / "edges.parquet")
    except FileNotFoundError:
        print("run `make data` first", file=sys.stderr)
        return 1
    df = generate(trees, edges, config.SYNTH_N_INCIDENTS)
    df.to_parquet(p / OUT_NAME, index=False)
    print(f"wrote data/processed/{OUT_NAME}: {len(df):,} SYNTHETIC complaints, "
          f"{df['synth_incident_id'].nunique():,} incidents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
