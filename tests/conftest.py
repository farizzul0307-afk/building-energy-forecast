import pytest

from energyfc.config import GenConfig
from energyfc.generate import generate


@pytest.fixture(scope="session")
def small():
    cfg = GenConfig(seed=3, days=75, buildings_per_type=1)
    data, meta = generate(cfg)
    return cfg, data, meta
