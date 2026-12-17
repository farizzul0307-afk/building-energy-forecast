"""Synthetic hourly data for several buildings in a hot-humid climate.

Weather and occupancy drive three end-use loads: cooling, lighting and plug loads.
Everything is simulated, so the true structure is known. No real building data is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ARCHETYPES, GenConfig, TARGETS

# Fixed-date public holidays (month, day) used by every building.
HOLIDAYS = [(1, 1), (2, 1), (5, 1), (8, 31), (9, 16), (12, 25)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_weather(idx: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(idx)
    doy = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy()
    seasonal = 27.5 + 1.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    diurnal = 3.5 * np.sin(2 * np.pi * (hour - 9) / 24)
    eps = rng.normal(0, 0.35, n)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.97 * ar[i - 1] + eps[i]
    temp = seasonal + diurnal + ar
    day_id = (idx.normalize() - idx[0].normalize()).days.to_numpy()
    cloud = np.clip(rng.beta(4, 2, day_id.max() + 1), 0.25, 1.0)[day_id]
    solar = np.clip(np.sin(np.pi * (hour - 6.5) / 12), 0, None) * cloud
    temp = temp - 1.2 * (1 - cloud) * np.clip(np.sin(np.pi * (hour - 6.5) / 12), 0, None)
    rh = np.clip(80 - 2.2 * (temp - 27.5) + rng.normal(0, 3, n), 40, 100)
    return pd.DataFrame({"temp": temp, "rh": rh, "solar": solar}, index=idx)


def occupancy(idx: pd.DatetimeIndex, params, rng: np.random.Generator, holiday_flag, school_break) -> np.ndarray:
    _, _, _, _, open_h, close_h, weekend, lunch = params
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    base = _sigmoid((h - open_h) / 0.7) - _sigmoid((h - close_h) / 0.7)
    base = base * (1 - lunch * np.exp(-((h - 12.75) ** 2) / 0.8))
    dow = idx.dayofweek.to_numpy()
    factor = np.where(dow >= 5, weekend, 1.0)
    factor = np.where(holiday_flag, np.minimum(factor, 0.1 + 0.5 * weekend), factor)
    factor = np.where(school_break, np.minimum(factor, 0.05), factor)
    day_id = (idx.normalize() - idx[0].normalize()).days.to_numpy()
    daily = rng.uniform(0.85, 1.05, day_id.max() + 1)[day_id]
    return np.clip(base * factor * daily, 0, 1.1)


def generate(cfg: GenConfig | None = None):
    """Return (data, meta). ``data`` has one row per building-hour."""
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    idx = pd.date_range(cfg.start, periods=cfg.days * 24, freq="h")
    weather = make_weather(idx, rng)
    fc_noise = np.cumsum(rng.normal(0, 0.15, len(idx)))
    fc_noise = fc_noise - pd.Series(fc_noise).rolling(48, min_periods=1).mean().to_numpy()
    weather["temp_fc"] = weather["temp"] + fc_noise * (cfg.forecast_temp_sd / max(fc_noise.std(), 1e-9))
    md = list(zip(idx.month, idx.day))
    holiday = np.array([m in HOLIDAYS for m in md])
    school_break = np.array([(m == 12 and d >= 15) or (m == 1 and d <= 5) or (m == 6 and 5 <= d <= 14) for m, d in md])

    frames, meta = [], []
    for kind, params in ARCHETYPES.items():
        area, plug_d, light_d, gain, *_ = params
        for k in range(cfg.buildings_per_type):
            name = f"{kind}_{k + 1}"
            scale = float(rng.uniform(0.7, 1.4))
            a = area * scale
            occ = occupancy(idx, params, rng, holiday, school_break)
            t, rh, sol = weather["temp"].to_numpy(), weather["rh"].to_numpy(), weather["solar"].to_numpy()
            setpoint = rng.uniform(22.0, 24.0)
            cooling = 5.0 * a * gain * (0.28 * np.clip(t - setpoint, 0, None) * (0.25 + 0.75 * occ)
                                  + 0.06 * sol * (0.4 + 0.6 * occ) + 0.012 * np.clip(rh - 70, 0, None) * occ + 0.15 * occ)
            lighting = a * light_d * (0.08 + 0.92 * occ) * (1 - 0.3 * sol)
            plug = a * plug_d * (0.22 + 0.78 * occ)
            loads = {}
            for tgt, arr in zip(TARGETS, (cooling, lighting, plug)):
                e = rng.normal(0, 0.05, len(idx))
                ar = np.zeros(len(idx))
                for i in range(1, len(idx)):
                    ar[i] = 0.8 * ar[i - 1] + e[i]
                loads[tgt] = np.clip(arr * np.exp(ar), 0, None)
            df = pd.DataFrame({"building": name, "archetype": kind, "time": idx, "occ": occ, **loads})
            frames.append(df)
            meta.append({"building": name, "archetype": kind, "area_k_m2": round(a, 3)})
    data = pd.concat(frames, ignore_index=True)
    data = data.merge(weather[["temp", "rh", "solar", "temp_fc"]].assign(time=idx), on="time")
    data["is_holiday"] = data["time"].map(dict(zip(idx, holiday))).astype(int)
    data["is_break"] = data["time"].map(dict(zip(idx, school_break))).astype(int)
    return data, pd.DataFrame(meta)
