"""Real fall reports loader: resolves text, never invents events, skips when absent."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stormwatch.io import falls_news
from stormwatch.io.projection import to_utm


class StubResolver:
    """Resolves 'near X' to a fixed point; anything else needs review."""

    def resolve(self, text, gps=None):
        x, y = to_utm(np.array([77.6]), np.array([12.92]))
        sure = "near" in text
        return SimpleNamespace(location=(float(x[0]), float(y[0])), tree_id=42 if sure else 7,
                               needs_review=not sure, confidence=0.9 if sure else 0.1)


def test_missing_file_returns_none(tmp_path):
    assert falls_news.load_reports(tmp_path / "nope.csv") is None


def test_missing_columns_rejected(tmp_path):
    p = tmp_path / "f.csv"
    pd.DataFrame({"date": ["2024-05-01"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        falls_news.load_reports(p)


def test_resolve_reports_keeps_one_row_per_report(tmp_path):
    p = tmp_path / "f.csv"
    pd.DataFrame({"date": ["2024-05-01", "2024-05-02"],
                  "location_text": ["tree fell near 9th main", "branch down somewhere"],
                  "source_url": ["https://a", "https://b"]}).to_csv(p, index=False)
    ev = falls_news.resolve_reports(falls_news.load_reports(p), StubResolver())
    assert len(ev) == 2
    assert ev["matched_tree_id"].tolist()[0] == 42 and pd.isna(ev["matched_tree_id"][1])
    assert ev["lon"].iloc[0] == pytest.approx(77.6, abs=1e-6)
    assert ev["source_url"].tolist() == ["https://a", "https://b"]


def test_main_skips_without_file(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(falls_news, "RAW_FILE", tmp_path / "falls_news.csv")
    assert falls_news.main() == 0
    assert "none are invented" in capsys.readouterr().out
