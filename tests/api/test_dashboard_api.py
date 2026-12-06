"""Dashboard API additions: posterior heat ring, reason codes, crew phone view."""

from __future__ import annotations

import pytest

from stormwatch import config

pytestmark = pytest.mark.skipif(not (config.DATA_PROCESSED / "synth_risk.parquet").exists(),
                                reason="needs `make data storms` (processed ward data)")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from stormwatch.api.main import app
    return TestClient(app)


def test_complaint_returns_posterior_ring(client):
    r = client.post("/complaints", json={"text": "tree leaning near 29th main road"}).json()
    pts = r["posterior_points"]
    assert 0 < len(pts) <= config.POSTERIOR_RING_MAX
    ps = [p for _, _, p in pts]
    assert ps == sorted(ps, reverse=True) and all(0 <= p <= 1 for p in ps)


def test_abstention_has_reason_codes(client):
    rows = client.get("/abstention").json()
    assert rows and all(r["code"] for r in rows)


def test_crew_view_and_latest_plan(client):
    assert client.get("/crew").status_code == 200
    client.post("/plan", json={"crews": 2, "storm_eta_h": 2})
    p = client.get("/plans/latest").json()
    tid = p["routes"][0]["stops"][0]["tree_id"]
    done = client.post("/events", json={"type": "crew_report", "payload": {"tree_id": tid}})
    assert tid in done.json()["done"]
