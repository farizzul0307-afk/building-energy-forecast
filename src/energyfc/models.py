"""Forecasting models.

* ``snaive``: the same hour one week earlier.
* ``ridge``: one regularised linear model per target.
* ``hgb``: one gradient boosting model per target (single-task).
* ``mlp_single``: one small neural net per target.
* ``mlp_multi``: one neural net with three outputs (multi-task, shared hidden layers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import TARGETS
from .features import FEATURES, LOAD_FEATURES

MODELS = ("snaive", "ridge", "hgb", "mlp_single", "mlp_multi")


def _x(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].copy()
    x[LOAD_FEATURES] = np.log1p(x[LOAD_FEATURES].clip(lower=0))
    return x


def _mlp(seed: int) -> MLPRegressor:
    return MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, learning_rate_init=2e-3,
                        batch_size=256, max_iter=60, early_stopping=True, n_iter_no_change=6,
                        validation_fraction=0.1, random_state=seed)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, stride: int = 3, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Fit every model on ``train`` and predict ``test``. Returns {model: DataFrame[target columns]} in kW/1000 m2."""
    preds: dict[str, pd.DataFrame] = {}
    preds["snaive"] = pd.DataFrame({t: test[f"{t}_snaive168"].to_numpy() for t in TARGETS})

    xtr, xte = _x(train), _x(test)
    ytr = {t: np.log1p(train[f"y_{t}"].to_numpy()) for t in TARGETS}

    ridge = {}
    for t in TARGETS:
        m = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(xtr, ytr[t])
        ridge[t] = np.expm1(m.predict(xte))
    preds["ridge"] = pd.DataFrame(ridge)

    hgb = {}
    for t in TARGETS:
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed)
        m.fit(xtr, ytr[t])
        hgb[t] = np.expm1(m.predict(xte))
    preds["hgb"] = pd.DataFrame(hgb)

    sub = slice(None, None, max(1, stride))
    xs = xtr.iloc[sub]
    scaler = StandardScaler().fit(xs)
    xs_s, xte_s = scaler.transform(xs), scaler.transform(xte)
    single = {}
    for t in TARGETS:
        ys = ytr[t][sub]
        mu, sd = ys.mean(), ys.std() + 1e-9
        m = _mlp(seed).fit(xs_s, (ys - mu) / sd)
        single[t] = np.expm1(m.predict(xte_s) * sd + mu)
    preds["mlp_single"] = pd.DataFrame(single)

    ymat = np.column_stack([ytr[t][sub] for t in TARGETS])
    mu, sd = ymat.mean(axis=0), ymat.std(axis=0) + 1e-9
    m = _mlp(seed).fit(xs_s, (ymat - mu) / sd)
    out = np.expm1(m.predict(xte_s) * sd + mu)
    preds["mlp_multi"] = pd.DataFrame({t: out[:, i] for i, t in enumerate(TARGETS)})

    for k, df in preds.items():
        preds[k] = df.clip(lower=0.0)
    return preds
