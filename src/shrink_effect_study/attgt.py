"""Callaway-Sant'Anna group-time average treatment effects, no covariates.

``ATT(g, t)`` is the effect in month ``t`` for the stores first treated in month ``g``. It is a
single clean 2x2 comparison: the change in mean shrink of the cohort from the base month ``g - 1``
to month ``t``, minus the same change for a control group that is untreated in both months:

* ``control="never"``: stores that never adopt;
* ``control="not_yet"``: never-treated stores plus stores whose adoption month is after both
  ``t`` and ``g`` (the cohort itself is never its own control).

Already-treated stores are never used as controls, which is what separates this estimator from
the two-way fixed-effects regression. Pre-treatment cells (``t < g - 1``) use the same base
month, so they are placebo effects relative to ``e = -1`` and can be tested jointly.

Every cell carries a per-store influence function ``psi`` such that
``estimate - truth ~= mean_i(psi_i)``; aggregations combine cells linearly, so their influence
functions are the same linear combinations. Aggregation weights are cohort sizes and are treated
as fixed (the cohort sizes are design constants here), so their sampling error is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panel import NEVER, Wide, to_wide

CONTROLS = ("never", "not_yet")


@dataclass(frozen=True)
class GroupTime:
    """All identified ATT(g, t) cells.

    ``cells`` has one row per cell with columns ``g``, ``t``, ``event_time``, ``att``,
    ``n_treated`` and ``n_control``; ``psi`` has shape (cells, stores).
    """

    cells: pd.DataFrame
    psi: np.ndarray
    group_sizes: dict[int, int]
    n_stores: int
    control: str

    def select(self, mask: np.ndarray) -> GroupTime:
        mask = np.asarray(mask, dtype=bool)
        return GroupTime(
            cells=self.cells[mask].reset_index(drop=True),
            psi=self.psi[mask],
            group_sizes=self.group_sizes,
            n_stores=self.n_stores,
            control=self.control,
        )

    @property
    def pre(self) -> GroupTime:
        """Pre-treatment placebo cells (``t < g - 1``)."""
        return self.select((self.cells["event_time"] < -1).to_numpy())

    @property
    def post(self) -> GroupTime:
        """Post-treatment cells (``t >= g``)."""
        return self.select((self.cells["event_time"] >= 0).to_numpy())


@dataclass(frozen=True)
class Aggregation:
    """A linear aggregation of ATT(g, t): labels, estimates and influence functions."""

    name: str
    labels: np.ndarray
    estimate: np.ndarray
    psi: np.ndarray  # (labels, stores)

    @property
    def se(self) -> np.ndarray:
        """Analytic standard error from the influence functions."""
        n = self.psi.shape[1]
        return np.sqrt((self.psi**2).sum(axis=1)) / n

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({self.name: self.labels, "att": self.estimate, "se": self.se})


def _dof(m: int) -> float:
    """Small-sample factor sqrt(m / (m - 1)) for a group's variance; 1 for a single store."""
    return float(np.sqrt(m / (m - 1))) if m > 1 else 1.0


def estimate_attgt(panel: pd.DataFrame | Wide, control: str = "never") -> GroupTime:
    """Estimate every identified ATT(g, t) against ``control`` stores."""
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}")
    w = panel if isinstance(panel, Wide) else to_wide(panel)
    n = w.n_stores
    cohorts = sorted(int(g) for g in np.unique(w.cohort) if g != NEVER)
    if not cohorts:
        raise ValueError("panel has no treated stores")
    if any(g <= 1 for g in cohorts):
        raise ValueError("every cohort needs at least one pre-treatment month")
    if control == "never" and not (w.cohort == NEVER).any():
        raise ValueError("control='never' needs never-treated stores; use 'not_yet'")

    sizes = {g: int((w.cohort == g).sum()) for g in cohorts}
    rows: list[dict] = []
    psis: list[np.ndarray] = []
    for g in cohorts:
        in_g = w.cohort == g
        base = g - 2  # column of month g - 1
        for col, month in enumerate(w.months):
            t = int(month)
            if t == g - 1:
                continue
            if control == "never":
                ctrl = w.cohort == NEVER
            else:
                ctrl = (w.cohort == NEVER) | (w.cohort > max(t, g))
            if not ctrl.any():
                continue
            delta = w.y[:, col] - w.y[:, base]
            mu_g, mu_c = delta[in_g].mean(), delta[ctrl].mean()
            psi = np.zeros(n)
            n_g, n_c = in_g.sum(), ctrl.sum()
            # n_g / (n_g - 1) is the usual small-sample correction to a difference-of-means
            # variance (a group of 40 stores otherwise understates its own sampling error by ~2.5%)
            psi[in_g] = (n / n_g) * _dof(n_g) * (delta[in_g] - mu_g)
            psi[ctrl] = -(n / n_c) * _dof(n_c) * (delta[ctrl] - mu_c)
            rows.append(
                {
                    "g": g,
                    "t": t,
                    "event_time": t - g,
                    "att": mu_g - mu_c,
                    "n_treated": int(in_g.sum()),
                    "n_control": int(ctrl.sum()),
                }
            )
            psis.append(psi)
    cells = pd.DataFrame(rows)
    return GroupTime(
        cells=cells, psi=np.vstack(psis), group_sizes=sizes, n_stores=n, control=control
    )


def _aggregate(
    gt: GroupTime, name: str, mask: np.ndarray, key: np.ndarray, weight: np.ndarray
) -> Aggregation:
    """Weighted average of the cells in ``mask``, one output per distinct ``key``."""
    cells = gt.cells
    labels = np.unique(key[mask])
    est = np.empty(len(labels))
    psi = np.empty((len(labels), gt.n_stores))
    for j, label in enumerate(labels):
        sel = mask & (key == label)
        wts = weight[sel] / weight[sel].sum()
        est[j] = float(wts @ cells.loc[sel, "att"].to_numpy())
        psi[j] = wts @ gt.psi[sel]
    return Aggregation(name=name, labels=labels, estimate=est, psi=psi)


def _cell_weights(gt: GroupTime) -> np.ndarray:
    return gt.cells["g"].map(gt.group_sizes).to_numpy(dtype=float)


def aggregate_simple(gt: GroupTime) -> Aggregation:
    """Average post-treatment ATT(g, t) over all treated store-months (cohort-size weights)."""
    mask = (gt.cells["event_time"] >= 0).to_numpy()
    key = np.zeros(len(gt.cells), dtype=int)
    return _aggregate(gt, "simple", mask, key, _cell_weights(gt))


def aggregate_dynamic(gt: GroupTime) -> Aggregation:
    """ATT by event time ``e = t - g`` (reference ``e = -1`` is omitted)."""
    mask = np.ones(len(gt.cells), dtype=bool)
    return _aggregate(gt, "event_time", mask, gt.cells["event_time"].to_numpy(), _cell_weights(gt))


def aggregate_by_cohort(gt: GroupTime) -> Aggregation:
    """Average post-treatment effect of each cohort (months weighted equally)."""
    mask = (gt.cells["event_time"] >= 0).to_numpy()
    return _aggregate(gt, "cohort", mask, gt.cells["g"].to_numpy(), np.ones(len(gt.cells)))


def aggregate_by_calendar(gt: GroupTime) -> Aggregation:
    """Average effect in each calendar month over the cohorts treated by then."""
    mask = (gt.cells["event_time"] >= 0).to_numpy()
    return _aggregate(gt, "month", mask, gt.cells["t"].to_numpy(), _cell_weights(gt))
