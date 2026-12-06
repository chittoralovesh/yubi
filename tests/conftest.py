from __future__ import annotations

import os

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

from illiquid_valuation.config import PipelineConfig
from illiquid_valuation.pipeline import TrainedSystem, build_system

settings.register_profile(
    "ci", derandomize=True, deadline=None, max_examples=60,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture(scope="session")
def system() -> TrainedSystem:
    """One small, fully trained system shared by the engine / API / invariant tests."""
    return build_system(PipelineConfig.small(), log=lambda *_: None)


@pytest.fixture(scope="session")
def test_rows(system):
    from illiquid_valuation.datasets import build_labeled

    sim = system.cfg.sim
    return build_labeled(system.store, range(sim.cal_end, sim.n_days), eligible_issuer=None,
                         cfg=system.cfg.data, augment=False)


@pytest.fixture(scope="session")
def last_snapshot(system):
    return system.store.snapshot(system.store.n_days - 1)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
