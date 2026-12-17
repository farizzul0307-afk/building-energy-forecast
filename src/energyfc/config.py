"""Configuration: building archetypes, targets and run settings."""
from __future__ import annotations

from dataclasses import dataclass

TARGETS = ("cooling", "lighting", "plug")

# archetype -> (floor area in 1000 m2, plug kW/1000m2, lighting kW/1000m2, cooling gain,
#               open hour, close hour, weekend occupancy, lunch dip)
ARCHETYPES = {
    "office": (5.0, 7.0, 6.0, 4.0, 8.0, 18.0, 0.08, 0.20),
    "retail": (3.5, 5.0, 12.0, 4.5, 10.0, 22.0, 0.95, 0.00),
    "school": (4.0, 3.0, 7.0, 3.2, 7.5, 15.5, 0.02, 0.10),
    "lab": (2.5, 18.0, 9.0, 6.0, 8.0, 19.0, 0.25, 0.15),
}


@dataclass(frozen=True)
class GenConfig:
    seed: int = 7
    start: str = "2024-01-01"
    days: int = 730
    buildings_per_type: int = 2
    forecast_temp_sd: float = 1.0  # error of the weather forecast used as a model input (deg C)


@dataclass(frozen=True)
class EvalConfig:
    horizons: tuple = (1, 24)
    n_folds: int = 3
    fold_days: int = 30
    mlp_stride: int = 3  # train the neural nets on every n-th hour to keep runs short
    seed: int = 0
