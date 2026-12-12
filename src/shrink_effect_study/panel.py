"""Conversion of the long store-month table into the wide arrays the estimators use."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NEVER = 0


@dataclass(frozen=True)
class Wide:
    """Balanced panel as arrays: ``y`` and ``d`` are (stores, months)."""

    stores: np.ndarray
    months: np.ndarray
    y: np.ndarray
    d: np.ndarray
    cohort: np.ndarray  # first treated month per store, 0 for never-treated

    @property
    def n_stores(self) -> int:
        return self.y.shape[0]

    @property
    def n_months(self) -> int:
        return self.y.shape[1]


def to_wide(panel: pd.DataFrame, outcome: str = "shrink") -> Wide:
    """Pivot a long panel (``store``, ``month``, ``cohort``, ``treated``) to wide arrays.

    Raises ``ValueError`` when the panel is not balanced or the treatment is not absorbing and
    consistent with the ``cohort`` column.
    """
    counts = panel.groupby("store").size()
    if counts.nunique() != 1 or panel.duplicated(["store", "month"]).any():
        raise ValueError("panel must be balanced: one row per store and month")
    ordered = panel.sort_values(["store", "month"], kind="stable")
    stores = ordered["store"].drop_duplicates().to_numpy()
    n_months = int(counts.iloc[0])
    months = ordered["month"].to_numpy()[:n_months]
    y = ordered[outcome].to_numpy(dtype=float).reshape(len(stores), n_months)
    d = ordered["treated"].to_numpy(dtype=float).reshape(len(stores), n_months)
    cohort = ordered["cohort"].to_numpy()[::n_months].astype(int)
    expected = (cohort[:, None] != NEVER) & (months[None, :] >= cohort[:, None])
    if not np.array_equal(expected, d.astype(bool)):
        raise ValueError("treatment must switch on once at the cohort month and stay on")
    return Wide(stores=stores, months=months, y=y, d=d, cohort=cohort)


def two_way_demean(a: np.ndarray) -> np.ndarray:
    """Two-way within transformation of a balanced (stores, months) array."""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()
