"""City plan bench: lists only fully built wards and plans one in a subprocess."""

import pytest

from bench import city_plan
from stormwatch import config


def test_built_wards_are_ready():
    for name in city_plan.built_wards():
        assert (config.ward_dir(name) / "synth_risk.parquet").exists()


def test_run_one_plans_a_ward():
    wards = city_plan.built_wards()
    if not wards:
        pytest.skip("no built ward")
    row = city_plan.run_one(wards[0])
    assert row["ward"] == wards[0] and row["stops"] > 0 and row["plan_s"] > 0
