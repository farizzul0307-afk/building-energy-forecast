import numpy as np
import pandas as pd
import pytest

from energyfc.config import EvalConfig
from energyfc.evaluate import fold_bounds, metrics, run_backtest, summarize


def test_metrics_known_values():
    m = metrics([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3)
    assert m["wape_pct"] == pytest.approx(100 * 4 / 60)
    assert m["nmbe_pct"] == pytest.approx(0.0)
    assert m["cv_rmse_pct"] == pytest.approx(100 * np.sqrt(8 / 3) / 20)


def test_metrics_bias_sign():
    assert metrics([10, 10], [12, 12])["nmbe_pct"] == pytest.approx(20.0)


def test_fold_bounds_are_contiguous():
    t = pd.Series(pd.date_range("2024-01-01", periods=24 * 100, freq="h"))
    b = fold_bounds(t, 3, 10)
    assert len(b) == 3
    assert b[0][1] == b[1][0] and b[1][1] == b[2][0]
    assert b[-1][1] == t.max() + pd.Timedelta(hours=1)


def test_backtest_trains_only_on_the_past(small):
    _, data, meta = small
    cfg = EvalConfig(horizons=(24,), n_folds=1, fold_days=7, mlp_stride=6)
    preds = run_backtest(data, meta, cfg, log=lambda *_: None)
    start = data["time"].max() + pd.Timedelta(hours=1) - pd.Timedelta(days=7)
    assert preds["target_time"].min() >= start
    assert set(preds["model"]) == {"snaive", "ridge", "hgb", "mlp_single", "mlp_multi"}
    assert np.isfinite(preds[["y_true", "y_pred"]].to_numpy()).all()
    assert (preds["y_pred"] >= 0).all()
    s = summarize(preds).set_index(["target", "model"])
    # cooling depends on weather, which seasonal naive cannot see; on tiny data only the best learned model is compared
    best = min(s.loc[("cooling", "ridge"), "cv_rmse_pct"], s.loc[("cooling", "hgb"), "cv_rmse_pct"])
    assert best < s.loc[("cooling", "snaive"), "cv_rmse_pct"]
