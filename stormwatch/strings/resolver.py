"""Complaint -> tree resolver (SPEC 5.3, I5): a Bayesian posterior over census trees.

Problem: given free text ("leaning honge tree on 4th crs near 27th main, Jayanagar"),
possibly with a GPS fix, say where the crew should go and which tree is meant, or send the
complaint to a human when unsure. Street trees are dense (median spacing ~3 m, ~200 per
named street in the dev ward), so the text alone rarely singles out one tree; the
resolver therefore returns a full posterior and a dispatch point, not just an argmax.

Idea:
  1. Normalise (abbreviations, transliteration variants, ordinals).
  2. Fuzzy fallback: tokens not in the gazetteer vocabulary are corrected to the nearest
     vocabulary word within edit distance 1-2 (banded DP over a BK-tree).
  3. One Aho-Corasick pass finds every gazetteer term (streets, landmarks, wards, hazard
     phrases); matches must sit on token boundaries and maximal ones win.
  4. Region: GPS if given; else, for two matched streets A and B, the points of each within
     NEAR_STREET_M of the other ("on A near B"), else all points of the matched street(s);
     plus landmark points. Candidates = k-d tree radius query around the region.
  5. Posterior (independent likelihood factors, uniform prior over candidates):
        P(i | text) oc  L_loc(d_i) * L_street(i) * L_species(i) * L_size(i)
     L_loc   = exp(-d^2 / 2 sigma_gps^2) with GPS, else exp(-d / s) off the text region;
     L_street = 1 if the tree's road is a named street, else eps_street; with two
                streets ("on A near B") a tree on B, not A, gets a further eps_secondary;
     L_species = 1 if the text names the tree's species, else eps_species (only applied
                 when the text names some species);
     L_size  = exp(beta * z(girth)) when the text says "big"/"dodda"/"huge".
  6. Dispatch point = posterior-weighted medoid, the candidate minimising the expected
     walking distance to the true tree (Bayes-optimal under L1 loss over candidates).
     Confidence = posterior mass within RESOLVER_RADIUS_M of the dispatch point; below
     RESOLVER_MIN_CONF the complaint goes to the human queue.

Time: O(n + z) matching for text length n and z matches, plus O(u * BK) for u unknown
tokens, plus O(r log T + c r) for r region points, T trees and c candidates, plus
O(c'^2) for the medoid over the c' <= RESOLVER_MAX_CAND most probable candidates.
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

BIG_WORDS = frozenset({"big", "huge", "dodda", "large", "giant", "old"})


@dataclass
class Resolution:
    text: str  # normalised + corrected text that was matched
    candidates: list[tuple[int, float]]  # (tree_id, score), best first, at most TOP_K
    streets: list[str] = field(default_factory=list)
    landmarks: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    needs_review: bool = True
    reason: str = ""
    location: tuple[float, float] | None = None  # UTM x, y of the dispatch point
    region_xy: tuple[float, float] | None = None  # centroid of the located region / GPS
    confidence: float = 0.0  # posterior mass within RESOLVER_RADIUS_M of `location`
    posterior: dict[int, float] = field(default_factory=dict, repr=False)  # tree -> P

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
        self.species_vocab = frozenset(w for s in self.tree_species for w in s)
        self.vocab |= self.species_vocab
        g = pd.to_numeric(trees.get("girth_cm", pd.Series(np.nan, index=trees.index)),
                          errors="coerce").to_numpy(float)
        med = np.nanmedian(g) if np.isfinite(g).any() else 0.0
        sd = np.nanstd(g) if np.isfinite(g).any() and np.nanstd(g) > 0 else 1.0
        self.girth_z = np.nan_to_num((g - med) / sd, nan=0.0).clip(-3, 3)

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
        gps_used = gps is not None and bool(np.all(np.isfinite(gps)))
        if gps_used:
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
        primary = {streets[0].key} if streets else set()  # hits are in text order
        post = self.posterior(c, d, set(norm.split()), set(res.streets), gps_used, primary)
        self._finish(res, c, post)
        return res

    def posterior(self, c: np.ndarray, d: np.ndarray, words: set[str], streets: set[str],
                  gps_used: bool, primary: set[str] | None = None) -> np.ndarray:
        """Normalised posterior over candidate trees c (see module docstring, step 5)."""
        if gps_used:
            logl = -(d**2) / (2 * config.RESOLVER_GPS_SIGMA_M**2)
        else:
            logl = -d / config.RESOLVER_REGION_SCALE_M
        if streets:
            on = np.isin(self.tree_street[c], list(streets))
            logl = logl + np.where(on, 0.0, np.log(config.RESOLVER_EPS_STREET))
            if primary and len(streets) > 1:  # "on A near B": the tree is on A
                first = np.isin(self.tree_street[c], list(primary))
                logl = logl + np.where(first, 0.0, np.log(config.RESOLVER_EPS_SECONDARY))
        named = words & self.species_vocab
        if named:
            hit = np.array([bool(self.tree_species[i] & named) for i in c])
            logl = logl + np.where(hit, 0.0, np.log(config.RESOLVER_EPS_SPECIES))
        if words & BIG_WORDS:
            logl = logl + config.RESOLVER_SIZE_BETA * self.girth_z[c]
        w = np.exp(logl - logl.max())
        return w / w.sum()

    def _finish(self, res: Resolution, c: np.ndarray, post: np.ndarray) -> None:
        order = np.argsort(-post, kind="stable")
        res.candidates = [(int(self.tree_ids[c[i]]), float(post[i]))
                          for i in order[: config.RESOLVER_TOP_K]]
        res.posterior = {int(self.tree_ids[c[i]]): float(post[i])
                         for i in order[: config.RESOLVER_MAX_CAND]}
        top = order[: config.RESOLVER_MAX_CAND]
        xy, pw = self.xy[c[top]], post[top]
        dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        j = int(np.argmin(dist @ pw))  # posterior-weighted medoid
        res.location = (float(xy[j, 0]), float(xy[j, 1]))
        res.confidence = float(pw[dist[j] <= config.RESOLVER_RADIUS_M].sum())
        if res.confidence < config.RESOLVER_MIN_CONF:
            res.needs_review = True
            res.reason = f"location uncertain: {res.confidence:.0%} of belief within " \
                         f"{config.RESOLVER_RADIUS_M:.0f} m"
        else:
            res.needs_review, res.reason = False, "ok"
