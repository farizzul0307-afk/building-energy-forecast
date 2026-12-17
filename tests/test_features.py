import numpy as np
import pandas as pd
import pytest

from energyfc.config import TARGETS
from energyfc.features import FEATURES, build


@pytest.mark.parametrize("h", [1, 6, 24])
def test_no_missing_values(small, h):
    _, data, meta = small
    f = build(data, meta, h)
    assert f[FEATURES].notna().all().all()
    assert (f["target_time"] - f["origin_time"] == pd.Timedelta(hours=h)).all()


def test_bad_horizon_rejected(small):
    _, data, meta = small
    with pytest.raises(ValueError):
        build(data, meta, 48)


@pytest.mark.parametrize("h", [1, 24])
def test_history_features_ignore_the_future(small, h):
    """Overwrite all loads after a cutoff: history features for origins up to it must not change."""
    _, data, meta = small
    cut = data["time"].min() + pd.Timedelta(days=40)
    changed = data.copy()
    changed.loc[changed["time"] > cut, list(TARGETS)] = 9999.0
    a, b = build(data, meta, h), build(changed, meta, h)
    ok = a["origin_time"] <= cut
    cols = [c for c in FEATURES if c.endswith(("roll24", "roll168")) or "_lag" in c]
    pd.testing.assert_frame_equal(a.loc[ok, cols].reset_index(drop=True), b.loc[ok, cols].reset_index(drop=True))
    # seasonal-naive columns look at target-24h/-168h, which never lie after the origin
    ok2 = a["target_time"] <= cut
    sn = [c for c in FEATURES if "snaive" in c]
    pd.testing.assert_frame_equal(a.loc[ok2, sn].reset_index(drop=True), b.loc[ok2, sn].reset_index(drop=True))


def test_loads_are_area_normalised(small):
    _, data, meta = small
    f = build(data, meta, 24)
    row = f.iloc[0]
    raw = data[(data["building"] == row["building"]) & (data["time"] == row["target_time"])]["cooling"].iloc[0]
    assert row["y_cooling"] * row["area"] == pytest.approx(raw)
