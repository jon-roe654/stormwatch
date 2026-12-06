"""Complaint -> tree resolver (SPEC 5.3, I5).

Problem: given free text ("leaning honge tree on 4th crs near 27th main, Jayanagar"),
possibly with a GPS fix, name the census tree the complaint is about, or send it to a
human when unsure.

Idea:
  1. Normalise (abbreviations, transliteration variants, ordinals).
  2. Fuzzy fallback: tokens not in the gazetteer vocabulary are corrected to the nearest
     vocabulary word within edit distance 1-2 (banded DP over a BK-tree).
  3. One Aho-Corasick pass finds every gazetteer term (streets, landmarks, wards, hazard
     phrases); matches must sit on token boundaries and maximal ones win.
  4. Geolocate: GPS if given; else, for two matched streets A and B, the points of each
     within NEAR_STREET_M of the other ("on A near B" = within about a block of the
     junction), else all points of the matched street(s); plus any landmark points.
  5. Candidate trees: k-d tree radius query (RESOLVER_RADIUS_M) around the region points.
     score = W_STREET [tree's road is a matched street] + W_DIST exp(-d / R)
             + W_SPECIES [complaint names the tree's species]  (all in [0, 1]).
     The human queue gets: no candidate, a top score below RESOLVER_MIN_SCORE, or a top
     score within RESOLVER_MIN_MARGIN of the runner-up (several trees fit equally well).

Time: O(n + z) matching for text length n and z matches, plus O(u * BK) for u unknown
tokens, plus O(r log T + c r) for r region points, T trees and c candidates.
Space: O(gazetteer + T).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.spatial.kdtree import KDTree
from stormwatch.strings.aho_corasick import AhoCorasick
from stormwatch.strings.bk_tree import BKTree
from stormwatch.strings.gazetteer import Term, common_names, species_words
from stormwatch.strings.normalise import normalise, tokens


@dataclass
class Resolution:
    text: str  # normalised + corrected text that was matched
    candidates: list[tuple[int, float]]  # (tree_id, score), best first, at most TOP_K
    streets: list[str] = field(default_factory=list)
    landmarks: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    needs_review: bool = True
    reason: str = ""
    location: tuple[float, float] | None = None  # UTM x, y of the best guess
    region_xy: tuple[float, float] | None = None  # centroid of the located region / GPS

    @property
    def tree_id(self) -> int | None:
        return self.candidates[0][0] if self.candidates else None

    @property
    def score(self) -> float:
        return self.candidates[0][1] if self.candidates else 0.0


def boundary_matches(text: str, hits: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Keep matches on token boundaries that are not strictly inside a longer match."""
    ok = [(a, b, p) for a, b, p in hits
          if (a == 0 or text[a - 1] == " ") and (b == len(text) or text[b] == " ")]
    ok.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out: list[tuple[int, int, int]] = []
    for a, b, p in ok:
        if not any(a >= a2 and b <= b2 and (b - a) < (b2 - a2) for a2, b2, _ in out):
            out.append((a, b, p))
    return out


class Resolver:
    def __init__(self, terms: list[Term], trees: pd.DataFrame, edges: pd.DataFrame) -> None:
        self.terms = terms
        self.ac = AhoCorasick([t.text for t in terms])
        self.vocab = {w for t in terms for w in t.text.split()}
        self.bk = BKTree(sorted(w for w in self.vocab
                                if len(w) >= config.FUZZY_MIN_LEN and w.isalpha()))
        self.tree_ids = trees["tree_id"].to_numpy(np.int64)
        x, y = to_utm(trees["lon"].to_numpy(), trees["lat"].to_numpy())
        self.xy = np.column_stack([x, y])
        self.kd = KDTree(self.xy)
        street = edges.set_index("edge_id")["name"].fillna("").astype(str).map(normalise)
        self.tree_street = street.reindex(trees["nearest_edge_id"]).fillna("").to_numpy()
        self.tree_species = species_words(trees["species_clean"], common_names())
        self.vocab |= {w for s in self.tree_species for w in s}

    def correct(self, toks: list[str]) -> list[str]:
        """Fuzzy-correct tokens unknown to the vocabulary (BK-tree, banded edit distance)."""
        out = []
        for t in toks:
            if t in self.vocab or len(t) < config.FUZZY_MIN_LEN or not t.isalpha():
                out.append(t)
                continue
            k = 1 if len(t) < config.FUZZY_SHORT_LEN else config.FUZZY_MAX_EDIT
            word, _ = self.bk.nearest(t, k)
            out.append(word or t)
        return out

    def _region(self, streets: list[Term], marks: list[Term]) -> np.ndarray:
        keys = sorted({t.key for t in streets})
        pts = {k: next(t.points for t in streets if t.key == k) for k in keys}
        region: list[np.ndarray] = []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                pa, pb = pts[a], pts[b]
                d2 = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)
                near = d2 <= config.NEAR_STREET_M**2
                region += [pa[near.any(1)], pb[near.any(0)]]
        region = [r for r in region if len(r)]
        if not region:
            region = [pts[k] for k in keys]
        region += [m.points for m in marks]
        return np.vstack(region) if region else np.empty((0, 2))

    def resolve(self, text: str, gps: tuple[float, float] | None = None) -> Resolution:
        """Best-matching trees for one complaint; gps = (lon, lat) if the reporter sent it."""
        norm = " ".join(self.correct(tokens(text)))
        hits = boundary_matches(norm, self.ac.find(norm))
        found = [self.terms[p] for _, _, p in hits]
        streets = [t for t in found if t.kind == "street"]
        marks = [t for t in found if t.kind == "landmark"]
        res = Resolution(norm, [], sorted({t.key for t in streets}),
                         sorted({t.key for t in marks}),
                         sorted({t.key for t in found if t.kind == "hazard"}))
        if gps is not None and np.all(np.isfinite(gps)):
            gx, gy = to_utm(np.array([gps[0]]), np.array([gps[1]]))
            region = np.array([[gx[0], gy[0]]])
        else:
            region = self._region(streets, marks)
        if len(region):
            res.region_xy = (float(region[:, 0].mean()), float(region[:, 1].mean()))
        if len(region) == 0:
            res.reason = "no location: no street, landmark or GPS found"
            return res
        cand = sorted({i for q in region for i in self.kd.query_radius(q, config.RESOLVER_RADIUS_M)})
        if not cand:
            res.reason = f"no tree within {config.RESOLVER_RADIUS_M:.0f} m of the located place"
            return res
        c = np.asarray(cand)
        d = np.sqrt(((self.xy[c][:, None, :] - region[None, :, :]) ** 2).sum(-1).min(1))
        words = set(norm.split())
        keys = set(res.streets)
        score = (config.RESOLVER_W_STREET * np.isin(self.tree_street[c], list(keys))
                 + config.RESOLVER_W_DIST * np.exp(-d / config.RESOLVER_RADIUS_M)
                 + config.RESOLVER_W_SPECIES * np.array([bool(self.tree_species[i] & words)
                                                         for i in c]))
        order = np.argsort(-score, kind="stable")[: config.RESOLVER_TOP_K]
        res.candidates = [(int(self.tree_ids[c[i]]), float(score[i])) for i in order]
        res.location = (float(self.xy[c[order[0]], 0]), float(self.xy[c[order[0]], 1]))
        margin = score[order[0]] - score[order[1]] if len(order) > 1 else np.inf
        if res.score < config.RESOLVER_MIN_SCORE:
            res.needs_review, res.reason = True, "low match score"
        elif margin < config.RESOLVER_MIN_MARGIN:
            res.needs_review, res.reason = True, "ambiguous: several trees match equally"
        else:
            res.needs_review, res.reason = False, "ok"
        return res
