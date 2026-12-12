from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shrink_effect_study.report import analyze
from shrink_effect_study.simulate import simulate_rollout


def make_panel(y: np.ndarray, cohort: np.ndarray) -> pd.DataFrame:
    """Long panel from a (stores, months) outcome array and a cohort per store (0 = never)."""
    n, t = y.shape
    months = np.arange(1, t + 1)
    cohort = np.asarray(cohort)
    treated = (cohort[:, None] != 0) & (months[None, :] >= cohort[:, None])
    return pd.DataFrame(
        {
            "store": np.repeat([f"S{i:03d}" for i in range(n)], t),
            "month": np.tile(months, n),
            "cohort": np.repeat(cohort, t),
            "treated": treated.astype(int).ravel(),
            "shrink": y.ravel(),
        }
    )


@pytest.fixture(scope="session")
def clean_panel() -> pd.DataFrame:
    """Default design with the noise switched off."""
    return simulate_rollout(11, noise=False)


@pytest.fixture(scope="session")
def noisy_panel() -> pd.DataFrame:
    return simulate_rollout(11)


@pytest.fixture(scope="session")
def analysis_11():
    return analyze(seed=11, control="not_yet", n_boot=499)
