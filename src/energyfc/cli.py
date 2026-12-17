"""Command line: ``python -m energyfc run``."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import EvalConfig, GenConfig
from .generate import generate
from .pipeline import run_all


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="energyfc", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "generate"):
        s = sub.add_parser(name)
        s.add_argument("--seed", type=int, default=7)
        s.add_argument("--days", type=int, default=730)
        s.add_argument("--per-type", type=int, default=2, help="buildings per archetype")
        s.add_argument("--out", default="outputs")
    sub.choices["run"].add_argument("--folds", type=int, default=3)
    sub.choices["run"].add_argument("--fold-days", type=int, default=30)
    a = p.parse_args(argv)
    cfg = GenConfig(seed=a.seed, days=a.days, buildings_per_type=a.per_type)
    if a.command == "run":
        run_all(cfg, EvalConfig(n_folds=a.folds, fold_days=a.fold_days), a.out)
    else:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        data, meta = generate(cfg)
        data.to_csv(out / "hourly_data.csv", index=False)
        meta.to_csv(out / "buildings.csv", index=False)
        print(f"wrote {len(data):,} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
