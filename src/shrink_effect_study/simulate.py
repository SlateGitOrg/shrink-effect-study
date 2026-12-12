"""Synthetic store-month panel for the self-checkout rollout.

150 stores are observed for 36 calendar months (2023-01 to 2025-12, month index 1..36).
Self-checkout lanes arrive in three waves of 40 stores (months 7, 16 and 25); 30 small-format
stores never get them. Shrink is inventory loss as a percent of sales.

Shrink in store ``i`` and month ``t``::

    baseline_i + 0.01 * t + season(t) + effect_it + extra_it + noise_it

* ``baseline_i ~ Normal(1.6, 0.35)``
* ``season``: December +0.25, August +0.05
* ``effect_it = min(0.06 * (e + 1), 0.72)`` for event time ``e = t - cohort >= 0``, else 0
* ``noise_it``: AR(1) with rho 0.3 and marginal sd 0.12 (omitted when ``noise=False``)
* ``extra_it``: only when ``pretrend=True``. The month-25 cohort drifts up by 0.03 per month over
  the 8 months before adoption and keeps that level afterwards, which violates parallel trends.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_MONTHS = 36
COHORT_MONTHS = (7, 16, 25)
COHORT_SIZE = 40
N_NEVER = 30
N_STORES = COHORT_SIZE * len(COHORT_MONTHS) + N_NEVER
NEVER = 0  # value of the ``cohort`` column for stores that never adopt

BASELINE_MEAN = 1.6
BASELINE_SD = 0.35
TREND_PER_MONTH = 0.01
SEASON = {12: 0.25, 8: 0.05}
AR_RHO = 0.3
NOISE_SD = 0.12
EFFECT_SLOPE = 0.06
EFFECT_CAP = 0.72
PRETREND_SLOPE = 0.03
PRETREND_MONTHS = 8


def true_effect(event_time: np.ndarray | int) -> np.ndarray:
    """True effect in percentage points at event time ``e`` (0 for ``e < 0``)."""
    e = np.asarray(event_time, dtype=float)
    return np.where(e >= 0, np.minimum(EFFECT_SLOPE * (e + 1.0), EFFECT_CAP), 0.0)


def month_label(month: int) -> str:
    """Calendar label for month index 1..36, from 2023-01."""
    year, m0 = divmod(month - 1, 12)
    return f"{2023 + year}-{m0 + 1:02d}"


def simulate_rollout(
    seed: int,
    pretrend: bool = False,
    all_treated: bool = False,
    noise: bool = True,
) -> pd.DataFrame:
    """Return a balanced store-month panel with the true effect of every cell.

    Columns: ``store``, ``month`` (1..36), ``date`` (``YYYY-MM``), ``cohort`` (first treated month,
    ``0`` for never-treated stores), ``treated`` (0/1), ``event_time`` (``month - cohort``, NaN for
    never-treated stores), ``effect`` (true treatment effect of the cell), ``shrink``.

    ``all_treated=True`` drops the never-treated stores, which leaves only timing groups.
    """
    rng = np.random.default_rng(seed)
    months = np.arange(1, N_MONTHS + 1)

    cohort = np.repeat(list(COHORT_MONTHS) + [NEVER], [COHORT_SIZE] * 3 + [N_NEVER])
    cohort = rng.permutation(cohort)
    baseline = rng.normal(BASELINE_MEAN, BASELINE_SD, N_STORES)

    calendar_month = (months - 1) % 12 + 1
    season = np.array([SEASON.get(int(m), 0.0) for m in calendar_month])
    common = TREND_PER_MONTH * months + season

    if noise:
        shocks = rng.normal(0.0, 1.0, (N_STORES, N_MONTHS))
        eps = np.empty((N_STORES, N_MONTHS))
        eps[:, 0] = NOISE_SD * shocks[:, 0]
        innovation_sd = NOISE_SD * np.sqrt(1.0 - AR_RHO**2)
        for t in range(1, N_MONTHS):
            eps[:, t] = AR_RHO * eps[:, t - 1] + innovation_sd * shocks[:, t]
    else:
        eps = np.zeros((N_STORES, N_MONTHS))

    treated = (cohort[:, None] != NEVER) & (months[None, :] >= cohort[:, None])
    event_time = np.where(cohort[:, None] != NEVER, months[None, :] - cohort[:, None], np.nan)
    effect = np.where(treated, true_effect(np.nan_to_num(event_time)), 0.0)

    extra = np.zeros((N_STORES, N_MONTHS))
    if pretrend:
        last = COHORT_MONTHS[-1]
        drift = PRETREND_SLOPE * np.clip(months - (last - 1 - PRETREND_MONTHS), 0, PRETREND_MONTHS)
        extra[cohort == last, :] = drift[None, :]

    shrink = baseline[:, None] + common[None, :] + effect + extra + eps

    panel = pd.DataFrame(
        {
            "store": np.repeat([f"S{i + 1:03d}" for i in range(N_STORES)], N_MONTHS),
            "month": np.tile(months, N_STORES),
            "cohort": np.repeat(cohort, N_MONTHS),
            "treated": treated.astype(int).ravel(),
            "event_time": event_time.ravel(),
            "effect": effect.ravel(),
            "shrink": shrink.ravel(),
        }
    )
    panel.insert(2, "date", panel["month"].map(month_label))
    if all_treated:
        panel = panel[panel["cohort"] != NEVER].reset_index(drop=True)
    return panel


def true_att(panel: pd.DataFrame) -> float:
    """Average true effect over all treated store-months of the panel."""
    return float(panel.loc[panel["treated"] == 1, "effect"].mean())
