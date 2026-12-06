"""Resolver, gazetteer and synthetic-complaint generator on a tiny hand-made map.

Map: "4th Cross Road" runs east-west at lat 12.92; "27th Main Road" runs north-south at
lon 77.59 and crosses it; "9th Main Road" runs north-south 500 m east.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stormwatch import config
from stormwatch.io.synth_complaints import corrupt, generate
from stormwatch.strings.gazetteer import build_gazetteer, species_words
from stormwatch.strings.resolver import Resolver, boundary_matches

LAT, LON = 12.92, 77.59
DLON_500M = 500 / (111_320 * np.cos(np.radians(LAT)))


@pytest.fixture(scope="module")
def world():
    edges = pd.DataFrame({
        "edge_id": [0, 1, 2],
        "name": ["4th Cross Road", "27th Main Road", "9th Main Road"],
        "coords": [[[LON - 0.003, LAT], [LON + 0.006, LAT]],
                   [[LON, LAT - 0.003], [LON, LAT + 0.003]],
                   [[LON + DLON_500M, LAT - 0.003], [LON + DLON_500M, LAT + 0.003]]],
    })
    dl = 1e-4  # ~11 m
    trees = pd.DataFrame({
        "tree_id": [10, 11, 12, 13],
        "lon": [LON + dl, LON + 0.002, LON + DLON_500M, LON + 0.0001],
        "lat": [LAT + 0.00005, LAT + 0.00005, LAT + 0.001, LAT + dl],
        "nearest_edge_id": [0, 0, 2, 1],
        "species_clean": ["Pongamia pinnata", "Delonix regia", "Ficus religiosa", "Mangifera indica"],
        "near_road": [True, True, True, True],
    })
    pois = pd.DataFrame({"kind": ["hospital"], "name": ["Shanti Hospital"],
                         "lon": [LON + DLON_500M], "lat": [LAT + 0.001]})
    terms = build_gazetteer(edges, pois, ["Jayanagar East"])
    return edges, trees, terms, Resolver(terms, trees, edges)


def test_gazetteer_terms(world):
    _, _, terms, _ = world
    texts = {t.text: t.kind for t in terms}
    assert texts["4th cross road"] == "street" and texts["4th cross"] == "street"
    assert texts["shanti hospital"] == "landmark" and texts["jayanagar east"] == "ward"
    assert texts["leaning"] == "hazard"
    assert all(len(t.points) for t in terms if t.kind == "street")


def test_junction_and_species_pick_the_tree(world):
    *_, r = world
    res = r.resolve("Honge tree leaning on 4th Crs Rd nr 27 Main")
    assert res.streets == ["27th main road", "4th cross road"]
    assert res.hazards == ["leaning"]
    assert res.tree_id == 10 and not res.needs_review
    assert len(res.candidates) <= config.RESOLVER_TOP_K


def test_typos_are_corrected(world):
    *_, r = world
    res = r.resolve("gulmohar trre crackd on 4th crosss roaad")
    assert "4th cross road" in res.streets
    assert res.tree_id == 11  # the gulmohar on 4th cross


def test_gps_and_landmark(world):
    *_, r = world
    assert r.resolve("tree fallen here", gps=(LON + DLON_500M, LAT + 0.001)).tree_id == 12
    assert r.resolve("peepal near shanti hospital").tree_id == 12


def test_unlocatable_goes_to_review(world):
    *_, r = world
    res = r.resolve("tree is leaning please help")
    assert res.needs_review and res.tree_id is None and "no location" in res.reason


def test_boundary_matches():
    text = "4th cross road near main"
    hits = [(0, 9, 0), (0, 14, 1), (4, 9, 2), (20, 24, 3), (21, 24, 4)]
    assert boundary_matches(text, hits) == [(0, 14, 1), (20, 24, 3)]


def test_species_words():
    words = species_words(pd.Series(["Pongamia pinnata", "Terminalia catappa", None]),
                          {"pongamia pinnata": "honge", "terminalia catappa": "indian almond"})
    assert words == [frozenset({"pongamia", "honge"}), frozenset({"terminalia", "almond"}),
                     frozenset()]


def test_generator_ground_truth(world):
    edges, trees, _, _ = world
    df = generate(trees, edges, n_incidents=3, seed=1)
    assert set(df["synth_tree_id"]) <= set(trees["tree_id"])
    assert df["synth_incident_id"].nunique() == 3
    assert df.groupby("synth_incident_id")["synth_tree_id"].nunique().eq(1).all()
    assert all(c.startswith("synth_") for c in df.columns
               if c not in ("complaint_id", "text", "gps_lon", "gps_lat"))
    assert (df["gps_lon"].isna() | df["gps_lon"].between(LON - 0.01, LON + 0.02)).all()
    again = generate(trees, edges, n_incidents=3, seed=1)
    pd.testing.assert_frame_equal(df, again)  # deterministic for a seed


def test_corrupt_counts_typos():
    rng = np.random.default_rng(0)
    text, n = corrupt("please send someone immediately", rng)
    assert n == sum(a != b for a, b in zip(text.split(), ["please", "send", "someone", "immediately"]))


def test_posterior_is_a_distribution_and_dispatch_is_confident(world):
    *_, r = world
    res = r.resolve("Honge tree leaning on 4th Crs Rd nr 27 Main")
    assert abs(sum(res.posterior.values()) - 1.0) < 1e-9
    assert res.candidates[0][1] == max(res.posterior.values())
    assert 0.0 <= res.confidence <= 1.0 and res.confidence >= config.RESOLVER_MIN_CONF
    assert res.location is not None


def test_first_named_street_is_primary(world):
    *_, r = world
    on_27th = r.resolve("tree leaning on 27th main road near 4th cross road")
    on_4th = r.resolve("tree leaning on 4th cross road near 27th main road")
    assert on_27th.tree_id == 13 and on_4th.tree_id == 10


def test_lettered_street_numbers_are_ordinalised():
    from stormwatch.strings.normalise import normalise

    assert normalise("28 B mn rd") == "28th b main road"
    assert normalise("4 crs") == "4th cross"
