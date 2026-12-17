import numpy as np
import pandas as pd

from energyfc.config import GenConfig, TARGETS
from energyfc.generate import generate


def test_deterministic(small):
    cfg, data, meta = small
    d2, m2 = generate(cfg)
    pd.testing.assert_frame_equal(data, d2)
    pd.testing.assert_frame_equal(meta, m2)


def test_shape_and_ranges(small):
    cfg, data, meta = small
    assert len(data) == cfg.days * 24 * len(meta)
    assert (data[list(TARGETS)] >= 0).all().all()
    assert data["temp"].between(10, 45).all()
    assert data["rh"].between(0, 100).all()
    assert data[["occ", *TARGETS]].notna().all().all()


def test_cooling_rises_with_temperature(small):
    _, data, _ = small
    office = data[(data["archetype"] == "office") & (data["occ"] > 0.8)]
    hot = office[office["temp"] > office["temp"].quantile(0.8)]["cooling"].mean()
    cool = office[office["temp"] < office["temp"].quantile(0.2)]["cooling"].mean()
    assert hot > cool


def test_weekends_quieter_for_offices(small):
    _, data, _ = small
    o = data[data["archetype"] == "office"].copy()
    o["wk"] = o["time"].dt.dayofweek >= 5
    assert o[o["wk"]]["plug"].mean() < 0.6 * o[~o["wk"]]["plug"].mean()


def test_forecast_error_matches_setting():
    d, _ = generate(GenConfig(seed=1, days=60, buildings_per_type=1, forecast_temp_sd=1.0))
    err = (d["temp_fc"] - d["temp"]).std()
    assert 0.5 < err < 1.6
