"""Store-clustered multiplier bootstrap, sup-t bands and the pre-trend Wald test.

Each store contributes one influence-function vector (its whole time series is summarised in
it), so drawing one multiplier per store is a bootstrap clustered by store. Multipliers follow
Mammen's two-point distribution (mean 0, variance 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .attgt import Aggregation, GroupTime

_SQRT5 = np.sqrt(5.0)
_MAMMEN_LOW = -(_SQRT5 - 1.0) / 2.0
_MAMMEN_HIGH = (_SQRT5 + 1.0) / 2.0
_MAMMEN_P_LOW = (_SQRT5 + 1.0) / (2.0 * _SQRT5)


def mammen_weights(rng: np.random.Generator, n_draws: int, n_units: int) -> np.ndarray:
    """Mammen multipliers, shape (draws, units)."""
    low = rng.random((n_draws, n_units)) < _MAMMEN_P_LOW
    return np.where(low, _MAMMEN_LOW, _MAMMEN_HIGH)


@dataclass(frozen=True)
class BandResult:
    """Pointwise and simultaneous 95% bands for an aggregation."""

    labels: np.ndarray
    estimate: np.ndarray
    se: np.ndarray
    pointwise_lo: np.ndarray
    pointwise_hi: np.ndarray
    simultaneous_lo: np.ndarray
    simultaneous_hi: np.ndarray
    critical_value: float
    alpha: float


def bootstrap_bands(
    agg: Aggregation, n_boot: int = 999, seed: int = 0, alpha: float = 0.05
) -> BandResult:
    """Pointwise normal intervals and sup-t simultaneous bands from a clustered bootstrap.

    The bootstrap standard error of each estimate is the inter-quartile-range sd of its draws
    (robust to a few extreme draws). The sup-t critical value is the ``1 - alpha`` quantile of
    the largest absolute studentised draw over all labels, floored at the pointwise value.
    """
    rng = np.random.default_rng(seed)
    n_units = agg.psi.shape[1]
    weights = mammen_weights(rng, n_boot, n_units)
    draws = weights @ agg.psi.T / n_units  # (draws, labels)
    q25, q75 = np.quantile(draws, [0.25, 0.75], axis=0)
    se = (q75 - q25) / (stats.norm.ppf(0.75) - stats.norm.ppf(0.25))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    valid = se > 0
    tmax = np.max(np.abs(draws[:, valid]) / se[valid], axis=1)
    crit = max(float(np.quantile(tmax, 1.0 - alpha)), z)
    est = agg.estimate
    return BandResult(
        labels=agg.labels,
        estimate=est,
        se=se,
        pointwise_lo=est - z * se,
        pointwise_hi=est + z * se,
        simultaneous_lo=est - crit * se,
        simultaneous_hi=est + crit * se,
        critical_value=crit,
        alpha=alpha,
    )


@dataclass(frozen=True)
class PretrendTest:
    statistic: float
    p_value: float
    n_cells: int
    n_boot: int


def pretrend_wald(gt: GroupTime, n_boot: int = 999, seed: int = 0) -> PretrendTest:
    """Joint Wald-type test that every pre-treatment ATT(g, t) is zero.

    Pre-treatment cells are placebo effects relative to ``e = -1``; all of them (42 on the
    default design) enter. The statistic is the sum of squared studentised cells, a Wald
    statistic with the diagonal of the covariance as weight matrix. The full-covariance Wald
    statistic is not used: with 150 stores and 42 strongly overlapping cells its inverse is
    near-singular and over-rejects (about 18% at a nominal 5% with an F reference). The
    reference distribution comes from the same store-clustered Mammen bootstrap as the bands:
    the cells' joint dependence is carried by the shared influence functions, so no covariance
    is inverted. The p-value is ``(1 + #{W* >= W}) / (n_boot + 1)``.
    """
    pre = gt.pre
    k, n = pre.psi.shape
    if k == 0:
        raise ValueError("no pre-treatment cells to test")
    theta = pre.cells["att"].to_numpy()
    var = (pre.psi**2).sum(axis=1) / n**2
    if not np.all(var > 0):
        raise ValueError("a pre-treatment cell has zero sampling variance")
    wald = float(np.sum(theta**2 / var))
    weights = mammen_weights(np.random.default_rng(seed), n_boot, n)
    draws = weights @ pre.psi.T / n
    boot = np.sum(draws**2 / var, axis=1)
    p = float((1 + np.sum(boot >= wald)) / (n_boot + 1))
    return PretrendTest(statistic=wald, p_value=p, n_cells=k, n_boot=n_boot)
