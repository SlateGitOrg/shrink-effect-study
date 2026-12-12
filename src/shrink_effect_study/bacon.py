"""Goodman-Bacon (2021) decomposition of the static TWFE coefficient.

For a balanced panel whose units are either never treated or switch on once and stay on, the
static two-way fixed-effects coefficient is a weighted average of every 2x2 difference-in-
differences that can be formed from the timing groups and the never-treated group::

    beta_TWFE = sum_j  weight_j * estimate_j

There are three kinds of comparison:

* ``treated_vs_never``: a timing group against the never-treated stores (a clean comparison);
* ``earlier_vs_later``: an earlier group against a later group that has not yet switched on, over
  the window before the later group's adoption (also clean);
* ``later_vs_already_treated``: a later group against an earlier group that is already treated,
  over the window after the earlier group's adoption. Its control stores are still changing
  because of the earlier treatment, so a growing effect is subtracted from the estimate.

The weights are variances of the treatment indicator within each 2x2 comparison; they are
non-negative and, once divided by their sum, add to one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panel import NEVER, Wide, to_wide, two_way_demean

TREATED_VS_NEVER = "treated_vs_never"
EARLIER_VS_LATER = "earlier_vs_later"
LATER_VS_ALREADY_TREATED = "later_vs_already_treated"
COMPARISON_TYPES = (TREATED_VS_NEVER, EARLIER_VS_LATER, LATER_VS_ALREADY_TREATED)


@dataclass(frozen=True)
class BaconResult:
    """All 2x2 comparisons with normalised weights.

    ``raw_weight_sum`` is the sum of the weights before normalisation; it equals the variance of
    the two-way demeaned treatment indicator, which is what the weights are supposed to add to.
    """

    table: pd.DataFrame
    raw_weight_sum: float

    @property
    def twfe(self) -> float:
        """Weighted sum of the 2x2 estimates: the TWFE coefficient."""
        return float((self.table["weight"] * self.table["estimate"]).sum())

    def by_type(self) -> pd.DataFrame:
        """Weight share, comparison count and weighted mean 2x2 estimate per comparison type."""
        rows = []
        for kind in COMPARISON_TYPES:
            part = self.table[self.table["type"] == kind]
            share = float(part["weight"].sum())
            mean = float((part["weight"] * part["estimate"]).sum() / share) if share > 0 else np.nan
            rows.append(
                {"type": kind, "count": len(part), "weight_share": share, "mean_estimate": mean}
            )
        return pd.DataFrame(rows)


def _window_change(y: np.ndarray, pre: slice, post: slice) -> float:
    """Mean change of the group's outcome from the ``pre`` window to the ``post`` window."""
    return float(y[post].mean() - y[pre].mean())


def bacon_decompose(panel: pd.DataFrame | Wide, outcome: str = "shrink") -> BaconResult:
    """Decompose the static TWFE coefficient of a balanced panel (see module docstring)."""
    w = panel if isinstance(panel, Wide) else to_wide(panel, outcome)
    n, big_t = w.n_stores, w.n_months
    timing = sorted(int(g) for g in np.unique(w.cohort) if g != NEVER)
    if any(g <= 1 for g in timing):
        raise ValueError("every timing group needs at least one pre-treatment month")

    # Group mean outcome paths and shares of stores.
    path = {g: w.y[w.cohort == g].mean(axis=0) for g in timing}
    share = {g: float((w.cohort == g).sum()) / n for g in timing}
    has_never = bool((w.cohort == NEVER).any())
    if has_never:
        path[NEVER] = w.y[w.cohort == NEVER].mean(axis=0)
        share[NEVER] = float((w.cohort == NEVER).sum()) / n
    # Share of months treated; month t is the first treated month, 1-indexed.
    dbar = {g: (big_t - g + 1) / big_t for g in timing}

    rows: list[dict] = []

    def add(kind: str, treated: int, control: int, est: float, raw: float) -> None:
        rows.append(
            {
                "type": kind,
                "treated_group": treated,
                "control_group": control,
                "estimate": est,
                "raw_weight": raw,
            }
        )

    for k in timing:
        pre, post = slice(0, k - 1), slice(k - 1, big_t)
        if has_never:
            n_k, n_u = share[k], share[NEVER]
            n_ku = n_k / (n_k + n_u)
            raw = (n_k + n_u) ** 2 * n_ku * (1 - n_ku) * dbar[k] * (1 - dbar[k])
            est = _window_change(path[k], pre, post) - _window_change(path[NEVER], pre, post)
            add(TREATED_VS_NEVER, k, NEVER, est, raw)

    for i, k in enumerate(timing):
        for lat in timing[i + 1 :]:
            n_kl = share[k] / (share[k] + share[lat])
            pair = share[k] + share[lat]
            # Early group as treated, late group still untreated: months 1 .. lat-1.
            pre, post = slice(0, k - 1), slice(k - 1, lat - 1)
            est = _window_change(path[k], pre, post) - _window_change(path[lat], pre, post)
            v = ((dbar[k] - dbar[lat]) / (1 - dbar[lat])) * ((1 - dbar[k]) / (1 - dbar[lat]))
            raw = (pair * (1 - dbar[lat])) ** 2 * n_kl * (1 - n_kl) * v
            add(EARLIER_VS_LATER, k, lat, est, raw)
            # Late group as treated, early group already treated: months k .. T.
            pre, post = slice(k - 1, lat - 1), slice(lat - 1, big_t)
            est = _window_change(path[lat], pre, post) - _window_change(path[k], pre, post)
            v = (dbar[lat] / dbar[k]) * ((dbar[k] - dbar[lat]) / dbar[k])
            raw = (pair * dbar[k]) ** 2 * n_kl * (1 - n_kl) * v
            add(LATER_VS_ALREADY_TREATED, lat, k, est, raw)

    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("no 2x2 comparison can be formed from this panel")
    raw_sum = float(table["raw_weight"].sum())
    table["weight"] = table["raw_weight"] / raw_sum
    table = table.drop(columns="raw_weight")
    return BaconResult(table=table, raw_weight_sum=raw_sum)


def treatment_variance(panel: pd.DataFrame | Wide) -> float:
    """Variance of the two-way demeaned treatment indicator (the target of the weights)."""
    w = panel if isinstance(panel, Wide) else to_wide(panel)
    return float((two_way_demean(w.d) ** 2).mean())
