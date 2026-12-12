"""Two-way fixed-effects estimates with store-clustered standard errors.

On a balanced panel, store and month fixed effects are removed exactly by the two-way within
transformation (Frisch-Waugh-Lovell), so the regressions below are plain OLS on demeaned arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .panel import NEVER, Wide, to_wide, two_way_demean


@dataclass(frozen=True)
class StaticTWFE:
    coef: float
    se: float
    n_stores: int
    n_obs: int

    @property
    def ci95(self) -> tuple[float, float]:
        z = stats.norm.ppf(0.975)
        return self.coef - z * self.se, self.coef + z * self.se


@dataclass(frozen=True)
class EventStudyTWFE:
    """Event-study coefficients relative to ``e = -1``; endpoints are binned."""

    event_time: np.ndarray
    coef: np.ndarray
    se: np.ndarray
    lo: int
    hi: int

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"event_time": self.event_time, "coef": self.coef, "se": self.se})


def _cluster_ols(x: np.ndarray, y: np.ndarray, n_stores: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS of ``y`` on ``x`` (both already demeaned) with store-clustered covariance.

    ``x`` has shape (stores * months, k); rows are ordered store by store.
    """
    n_obs, k = x.shape
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    scores = (x * resid[:, None]).reshape(n_stores, -1, k).sum(axis=1)  # (stores, k)
    meat = scores.T @ scores
    scale = n_stores / (n_stores - 1) * (n_obs - 1) / (n_obs - k)
    cov = scale * xtx_inv @ meat @ xtx_inv
    return beta, cov


def static_twfe(panel: pd.DataFrame | Wide, outcome: str = "shrink") -> StaticTWFE:
    """Static TWFE: ``shrink ~ treated + store FE + month FE``."""
    w = panel if isinstance(panel, Wide) else to_wide(panel, outcome)
    d = two_way_demean(w.d).reshape(-1, 1)
    y = two_way_demean(w.y).reshape(-1)
    beta, cov = _cluster_ols(d, y, w.n_stores)
    return StaticTWFE(
        coef=float(beta[0]),
        se=float(np.sqrt(cov[0, 0])),
        n_stores=w.n_stores,
        n_obs=y.size,
    )


def event_time_dummies(w: Wide, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Event-time indicator cube (stores, months, k) for ``e`` in ``lo..hi`` except ``-1``.

    Event times at or below ``lo`` fall in the ``lo`` bin and at or above ``hi`` in the ``hi`` bin.
    Never-treated stores have all indicators at zero.
    """
    if not lo < -1 < hi:
        raise ValueError("need lo < -1 < hi")
    levels = np.array([e for e in range(lo, hi + 1) if e != -1])
    treated_store = (w.cohort != NEVER)[:, None]
    e = np.where(treated_store, w.months[None, :] - w.cohort[:, None], 0)
    e = np.clip(e, lo, hi)
    cube = (e[:, :, None] == levels[None, None, :]) & treated_store[:, :, None]
    return cube.astype(float), levels


def event_study_twfe(
    panel: pd.DataFrame | Wide, lo: int = -6, hi: int = 12, outcome: str = "shrink"
) -> EventStudyTWFE:
    """Event-study TWFE with binned endpoints, reference period ``e = -1``."""
    w = panel if isinstance(panel, Wide) else to_wide(panel, outcome)
    cube, levels = event_time_dummies(w, lo, hi)
    x = np.stack([two_way_demean(cube[:, :, j]).reshape(-1) for j in range(cube.shape[2])], axis=1)
    y = two_way_demean(w.y).reshape(-1)
    beta, cov = _cluster_ols(x, y, w.n_stores)
    return EventStudyTWFE(event_time=levels, coef=beta, se=np.sqrt(np.diag(cov)), lo=lo, hi=hi)
