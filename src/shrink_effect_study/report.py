"""End-to-end analysis of one simulated rollout, shared by the CLI and the notebooks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attgt import (
    Aggregation,
    GroupTime,
    aggregate_dynamic,
    aggregate_simple,
    estimate_attgt,
)
from .bacon import BaconResult, bacon_decompose, treatment_variance
from .inference import BandResult, PretrendTest, bootstrap_bands, pretrend_wald
from .panel import to_wide
from .simulate import simulate_rollout, true_att, true_effect
from .twfe import EventStudyTWFE, StaticTWFE, event_study_twfe, static_twfe

TABLE_LO = -6
TABLE_HI = 12


@dataclass(frozen=True)
class Analysis:
    seed: int
    control: str
    pretrend: bool
    panel: pd.DataFrame
    true_att: float
    twfe: StaticTWFE
    twfe_event: EventStudyTWFE
    bacon: BaconResult
    group_time: GroupTime
    dynamic: Aggregation
    dynamic_bands: BandResult
    simple: Aggregation
    simple_bands: BandResult
    pretrend_test: PretrendTest

    def dynamic_table(self, lo: int = TABLE_LO, hi: int = TABLE_HI) -> pd.DataFrame:
        """ATT(e) with both bands, the TWFE event-study coefficient and the true effect."""
        b = self.dynamic_bands
        by_e = {int(e): i for i, e in enumerate(b.labels)}
        tw = {
            int(e): c for e, c in zip(self.twfe_event.event_time, self.twfe_event.coef, strict=True)
        }
        rows = []
        for e in range(lo, hi + 1):
            row = {"event_time": e, "true": float(true_effect(e)), "twfe": tw.get(e, 0.0)}
            if e in by_e:
                i = by_e[e]
                row.update(
                    att=b.estimate[i],
                    point_lo=b.pointwise_lo[i],
                    point_hi=b.pointwise_hi[i],
                    sup_lo=b.simultaneous_lo[i],
                    sup_hi=b.simultaneous_hi[i],
                )
            else:  # the reference month, zero by construction
                row.update(att=0.0, point_lo=0.0, point_hi=0.0, sup_lo=0.0, sup_hi=0.0)
            rows.append(row)
        return pd.DataFrame(rows)


def analyze(
    seed: int = 11,
    control: str = "not_yet",
    pretrend: bool = False,
    n_boot: int = 999,
) -> Analysis:
    """Simulate the rollout with ``seed`` and run every estimator on it."""
    panel = simulate_rollout(seed, pretrend=pretrend)
    wide = to_wide(panel)
    gt = estimate_attgt(wide, control)
    dynamic = aggregate_dynamic(gt)
    simple = aggregate_simple(gt)
    return Analysis(
        seed=seed,
        control=control,
        pretrend=pretrend,
        panel=panel,
        true_att=true_att(panel),
        twfe=static_twfe(wide),
        twfe_event=event_study_twfe(wide),
        bacon=bacon_decompose(wide),
        group_time=gt,
        dynamic=dynamic,
        dynamic_bands=bootstrap_bands(dynamic, n_boot=n_boot, seed=seed),
        simple=simple,
        simple_bands=bootstrap_bands(simple, n_boot=n_boot, seed=seed),
        pretrend_test=pretrend_wald(gt),
    )


def format_report(a: Analysis) -> str:
    """Plain-text report printed by ``shrink-effect-study report``."""
    wide = to_wide(a.panel)
    lines = [
        f"shrink-effect-study report: seed={a.seed} control={a.control} pretrend={a.pretrend}",
        f"panel: {wide.n_stores} stores x {wide.n_months} months, "
        f"{int((wide.cohort == 0).sum())} never treated",
        "",
        "Dynamic ATT(e): percentage points of shrink, e = months since the lanes went in",
        f"  pointwise 95% CI and sup-t 95% band (critical value "
        f"{a.dynamic_bands.critical_value:.2f})",
        f"{'e':>4} {'true':>7} {'TWFE':>7} {'ATT(e)':>8}  {'pointwise 95%':>17}  {'sup-t 95%':>17}",
    ]
    for r in a.dynamic_table().itertuples():
        point = f"[{r.point_lo:6.3f},{r.point_hi:6.3f}]"
        sup = f"[{r.sup_lo:6.3f},{r.sup_hi:6.3f}]"
        mark = "  (reference)" if r.event_time == -1 else ""
        lines.append(
            f"{r.event_time:>4} {r.true:7.3f} {r.twfe:7.3f} {r.att:8.3f}  {point:>17}  {sup:>17}"
            f"{mark}"
        )
    sb = a.simple_bands
    lo, hi = sb.pointwise_lo[0], sb.pointwise_hi[0]
    lines += [
        "",
        "Average effect on treated store-months (percentage points)",
        f"  true ATT                  {a.true_att:7.3f}",
        f"  CS simple ATT             {a.simple.estimate[0]:7.3f}   95% CI [{lo:.3f}, {hi:.3f}]",
        f"  TWFE static coefficient   {a.twfe.coef:7.3f}   "
        f"(cluster se {a.twfe.se:.3f}; {a.twfe.coef / a.true_att:.0%} of the true ATT)",
        "",
        "Goodman-Bacon decomposition of the TWFE coefficient",
        f"{'comparison':<26} {'count':>5} {'weight':>8} {'mean 2x2':>9}",
    ]
    for r in a.bacon.by_type().itertuples():
        mean = "      n/a" if np.isnan(r.mean_estimate) else f"{r.mean_estimate:9.3f}"
        lines.append(f"{r.type:<26} {r.count:>5} {r.weight_share:8.1%} {mean}")
    lines += [
        f"  raw weights sum to {a.bacon.raw_weight_sum:.6f} = variance of the demeaned "
        f"treatment {treatment_variance(wide):.6f}",
        f"  weighted sum {a.bacon.twfe:.4f} = TWFE {a.twfe.coef:.4f}",
    ]
    pt = a.pretrend_test
    lines += [
        "",
        f"Pre-trend Wald test on {pt.n_cells} pre-treatment ATT(g, t) cells: "
        f"W = {pt.statistic:.1f}, p = {pt.p_value:.4f}",
    ]
    return "\n".join(lines)
