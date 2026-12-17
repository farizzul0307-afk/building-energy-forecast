"""Rolling-origin evaluation and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EvalConfig, TARGETS
from .features import build
from .models import MODELS, fit_predict


def metrics(y_true, y_pred) -> dict:
    """CV(RMSE) and NMBE as in building-energy practice, plus MAE and MAPE-free WAPE."""
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    err = p - y
    mean = max(float(y.mean()), 1e-9)
    return {
        "cv_rmse_pct": 100 * float(np.sqrt((err ** 2).mean())) / mean,
        "nmbe_pct": 100 * float(err.sum() / (len(y) * mean)),
        "wape_pct": 100 * float(np.abs(err).sum() / max(y.sum(), 1e-9)),
        "mae": float(np.abs(err).mean()),
    }


def fold_bounds(times: pd.Series, n_folds: int, fold_days: int):
    end = times.max() + pd.Timedelta(hours=1)
    bounds = []
    for i in range(n_folds, 0, -1):
        bounds.append((end - pd.Timedelta(days=fold_days * i), end - pd.Timedelta(days=fold_days * (i - 1))))
    return bounds


def run_backtest(data: pd.DataFrame, meta: pd.DataFrame, cfg: EvalConfig | None = None, log=print) -> pd.DataFrame:
    """Expanding-window backtest. Training rows must have *target* times before the fold starts."""
    cfg = cfg or EvalConfig()
    area = meta.set_index("building")["area_k_m2"]
    rows = []
    for h in cfg.horizons:
        feats = build(data, meta, h)
        for k, (start, stop) in enumerate(fold_bounds(data["time"], cfg.n_folds, cfg.fold_days)):
            train = feats[feats["target_time"] < start]
            test = feats[(feats["target_time"] >= start) & (feats["target_time"] < stop)]
            log(f"  horizon {h}h, fold {k + 1}/{cfg.n_folds}: train {len(train):,} rows, test {len(test):,} rows")
            preds = fit_predict(train, test, stride=cfg.mlp_stride, seed=cfg.seed)
            a = test["building"].map(area).to_numpy()
            for model, df in preds.items():
                for t in TARGETS:
                    rows.append(pd.DataFrame({
                        "building": test["building"].to_numpy(), "target_time": test["target_time"].to_numpy(),
                        "horizon": h, "fold": k + 1, "target": t, "model": model,
                        "y_true": test[f"y_{t}"].to_numpy() * a, "y_pred": df[t].to_numpy() * a}))
    return pd.concat(rows, ignore_index=True)


def summarize(preds: pd.DataFrame, by=("horizon", "target", "model")) -> pd.DataFrame:
    out = []
    for key, g in preds.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, key)), **metrics(g["y_true"], g["y_pred"])})
    res = pd.DataFrame(out)
    if "model" in res:
        res["model"] = pd.Categorical(res["model"], categories=list(MODELS), ordered=True)
    sort_cols = [c for c in by if c != "model"] + (["model"] if "model" in by else [])
    return res.sort_values(sort_cols).reset_index(drop=True)
