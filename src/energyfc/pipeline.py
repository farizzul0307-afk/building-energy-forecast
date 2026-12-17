"""End-to-end run: generate -> backtest -> summaries, figures and web data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import report
from .config import EvalConfig, GenConfig
from .evaluate import run_backtest, summarize
from .generate import generate


def run_all(cfg: GenConfig | None = None, ecfg: EvalConfig | None = None, out_dir="outputs", quiet=False) -> dict:
    cfg, ecfg = cfg or GenConfig(), ecfg or EvalConfig()
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    log = (lambda *_: None) if quiet else (lambda m: print(m, flush=True))

    log("1/4 generating synthetic building data")
    data, meta = generate(cfg)
    data.to_csv(out / "hourly_data.csv", index=False)
    meta.to_csv(out / "buildings.csv", index=False)

    log("2/4 rolling-origin backtest")
    preds = run_backtest(data, meta, ecfg, log)
    preds.to_csv(out / "predictions.csv", index=False)

    log("3/4 metrics")
    summary = summarize(preds)
    preds = preds.merge(meta[["building", "archetype"]], on="building")
    by_arch = summarize(preds, by=("horizon", "archetype", "target", "model"))
    summary.to_csv(out / "metrics.csv", index=False)
    by_arch.to_csv(out / "metrics_by_archetype.csv", index=False)

    log("4/4 figures, summary and web data")
    report.fig_week(preds, out / "figures" / "week_forecast.png", meta["building"].iloc[0], horizon=max(ecfg.horizons))
    report.fig_models(summary, out / "figures" / "model_comparison.png")
    report.fig_archetype(by_arch, out / "figures" / "by_archetype.png")
    report.write_web_json(out / "explorer_data.json", preds, meta, summary, horizon=max(ecfg.horizons))
    info = {"seed": cfg.seed, "n_rows": len(data), "n_buildings": len(meta), "days": cfg.days, "n_folds": ecfg.n_folds,
            "fold_days": ecfg.fold_days, "horizons": list(ecfg.horizons)}
    hg = by_arch[(by_arch["model"] == "hgb")].round(2)
    report.write_summary(out / "summary.md", info, summary.round(2), hg[["horizon", "archetype", "target", "cv_rmse_pct", "nmbe_pct", "wape_pct"]])
    log(f"done: {out.resolve()}")
    return {"summary": summary, "by_archetype": by_arch}
