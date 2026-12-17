"""Leakage-safe features for direct multi-horizon forecasting.

A forecast is made at an *origin* hour t for the target hour t+h. Features use
load history up to t, calendar facts about t+h, and a *forecast* of the weather at
t+h (actual weather plus noise), which is what a real system would have.
Loads are divided by floor area so one model can serve buildings of any size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGETS

LAGS = (0, 1, 2, 3, 23, 24, 25, 47, 48, 167, 168)
LOAD_FEATURES = (
    [f"{t}_lag{l}" for t in TARGETS for l in LAGS]
    + [f"{t}_{s}" for t in TARGETS for s in ("roll24", "roll168", "snaive24", "snaive168")]
)
OTHER = ["hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday", "is_break", "month_sin", "month_cos",
         "temp_fc", "rh_now", "solar_fc_proxy", "temp_now", "archetype", "area"]
FEATURES = LOAD_FEATURES + OTHER


def build(data: pd.DataFrame, meta: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per (building, origin). Columns: FEATURES, targets y_<name>, time columns."""
    if not 1 <= horizon <= 24:
        raise ValueError("horizon must be between 1 and 24 hours")
    arche = {a: i for i, a in enumerate(sorted(meta["archetype"].unique()))}
    area = meta.set_index("building")["area_k_m2"]
    kind = meta.set_index("building")["archetype"]
    frames = []
    for b, g in data.groupby("building", sort=False):
        g = g.sort_values("time").reset_index(drop=True)
        a = float(area[b])
        n = len(g)
        origins = np.arange(168, n - horizon)
        target = origins + horizon
        f = {"building": b, "origin_time": g["time"].to_numpy()[origins], "target_time": g["time"].to_numpy()[target]}
        for t in TARGETS:
            y = g[t].to_numpy() / a
            s = pd.Series(y)
            for lag in LAGS:
                f[f"{t}_lag{lag}"] = y[origins - lag]
            f[f"{t}_roll24"] = s.rolling(24).mean().to_numpy()[origins]
            f[f"{t}_roll168"] = s.rolling(168).mean().to_numpy()[origins]
            f[f"{t}_snaive24"] = y[target - 24]
            f[f"{t}_snaive168"] = y[target - 168]
            f[f"y_{t}"] = y[target]
        tt = pd.DatetimeIndex(f["target_time"])
        f["hour_sin"] = np.sin(2 * np.pi * tt.hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * tt.hour / 24)
        f["dow"] = tt.dayofweek.to_numpy()
        f["is_weekend"] = (tt.dayofweek >= 5).astype(int)
        f["is_holiday"] = g["is_holiday"].to_numpy()[target]
        f["is_break"] = g["is_break"].to_numpy()[target]
        f["month_sin"] = np.sin(2 * np.pi * tt.month / 12)
        f["month_cos"] = np.cos(2 * np.pi * tt.month / 12)
        f["temp_fc"] = g["temp_fc"].to_numpy()[target]
        f["rh_now"] = g["rh"].to_numpy()[origins]
        # clear-sky shape for the target hour: a deterministic proxy, not the true cloud cover
        f["solar_proxy_tmp"] = np.clip(np.sin(np.pi * (tt.hour.to_numpy() - 6.5) / 12), 0, None)
        f["solar_fc_proxy"] = f.pop("solar_proxy_tmp")
        f["temp_now"] = g["temp"].to_numpy()[origins]
        f["archetype"] = arche[kind[b]]
        f["area"] = a
        frames.append(pd.DataFrame(f))
    out = pd.concat(frames, ignore_index=True)
    return out
