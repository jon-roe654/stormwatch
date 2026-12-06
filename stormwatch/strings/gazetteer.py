"""Gazetteer of place names and hazard phrases for the complaint resolver (SPEC 5.3).

Problem: one dictionary of everything a complaint can name (streets, landmarks, wards,
hazard phrases), each with the map points it refers to, for Aho-Corasick matching.

Idea: normalise every name with strings/normalise.py; a street is located by points
sampled every SNAP_SAMPLE_STEP_M along all OSM edges carrying its name (generic names like
"3rd Cross Road" repeat across blocks, so a street term may cover several pieces). A
street "X Road" also gets the alias "X", since complaints often drop "road".

Time: O(S) to group S edge samples by name, O(total term length) to normalise.
Space: O(S + terms).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.clean import SPECIES_FILE
from stormwatch.io.projection import to_utm
from stormwatch.spatial.snap import edge_samples
from stormwatch.strings.normalise import normalise

HAZARD_PHRASES = (
    "leaning", "lean", "tilted", "tilting", "crack", "cracked", "branch hanging",
    "hanging branch", "broken branch", "roots exposed", "uprooted", "about to fall",
    "fallen", "fell", "dead tree", "termite", "hollow", "bending", "swaying",
)
GENERIC_WORDS = frozenset({"tree", "road", "main", "cross", "the", "of", "india", "indian"})


@dataclass(frozen=True)
class Term:
    text: str  # normalised, what the automaton matches
    kind: str  # street | landmark | ward | hazard
    key: str  # canonical name shared by aliases (e.g. the street name)
    points: np.ndarray = field(repr=False)  # (k, 2) UTM metres; empty for ward / hazard


def street_terms(edges: pd.DataFrame) -> list[Term]:
    """One term per distinct normalised street name (+ alias without trailing 'road')."""
    pts, owner, _ = edge_samples(edges, config.SNAP_SAMPLE_STEP_M)
    names = edges["name"].fillna("").astype(str).map(normalise).to_numpy()
    by_name: dict[str, list[int]] = {}
    for i, row in enumerate(owner):
        if names[row]:
            by_name.setdefault(names[row], []).append(i)
    out: list[Term] = []
    for name, idx in sorted(by_name.items()):
        p = pts[np.asarray(idx)]
        out.append(Term(name, "street", name, p))
        words = name.split()
        if len(words) >= 2 and words[-1] == "road":
            out.append(Term(" ".join(words[:-1]), "street", name, p))
    return out


def landmark_terms(pois: pd.DataFrame) -> list[Term]:
    """Named POIs (hospitals, fire stations) as point landmarks; generic names skipped."""
    out: list[Term] = []
    named = pois.dropna(subset=["name"])
    for name, grp in named.groupby(named["name"].map(normalise)):
        if not name or len(name.split()) < 2:  # "clinic", "hospital": too generic
            continue
        x, y = to_utm(grp["lon"].to_numpy(), grp["lat"].to_numpy())
        out.append(Term(name, "landmark", name, np.column_stack([x, y])))
    return out


def ward_terms(ward_names: list[str]) -> list[Term]:
    empty = np.empty((0, 2))
    return [Term(n, "ward", n, empty) for n in sorted({normalise(w) for w in ward_names}) if n]


def hazard_terms() -> list[Term]:
    empty = np.empty((0, 2))
    return [Term(normalise(h), "hazard", normalise(h), empty) for h in HAZARD_PHRASES]


def build_gazetteer(
    edges: pd.DataFrame, pois: pd.DataFrame | None = None, ward_names: list[str] | None = None
) -> list[Term]:
    """All terms; a text claimed by several kinds keeps the first (street > landmark > ...)."""
    terms = street_terms(edges)
    terms += landmark_terms(pois if pois is not None else pd.DataFrame(columns=["name"]))
    terms += ward_terms(ward_names or []) + hazard_terms()
    seen: set[str] = set()
    out = []
    for t in terms:
        if t.text not in seen:
            seen.add(t.text)
            out.append(t)
    return out


def common_names() -> dict[str, str]:
    """lower-case scientific name -> common name, from io/species_canonical.csv."""
    table = pd.read_csv(SPECIES_FILE)
    return {str(a).lower(): str(b) for a, b in zip(table["scientific"], table["common"])}


def species_words(species_clean: pd.Series, vocab: dict[str, str]) -> list[frozenset[str]]:
    """Words that identify each tree's species: genus + common-name words (non-generic).

    vocab: lower-case scientific name -> common name (see common_names()).
    """
    out = []
    for sp in species_clean.fillna("").astype(str):
        words = set()
        if sp:
            words.add(sp.split()[0].lower())
            words.update(normalise(vocab.get(sp.lower(), "")).split())
        out.append(frozenset(w for w in words if w not in GENERIC_WORDS and len(w) > 2))
    return out
