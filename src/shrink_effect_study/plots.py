"""Matplotlib figures: event-study comparison and the Bacon weight-vs-estimate scatter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .bacon import (  # noqa: E402
    COMPARISON_TYPES,
    EARLIER_VS_LATER,
    LATER_VS_ALREADY_TREATED,
    TREATED_VS_NEVER,
    BaconResult,
)
from .report import Analysis  # noqa: E402

TYPE_COLOURS = {
    TREATED_VS_NEVER: "#1b7837",
    EARLIER_VS_LATER: "#2166ac",
    LATER_VS_ALREADY_TREATED: "#b2182b",
}
TYPE_LABELS = {
    TREATED_VS_NEVER: "treated vs never treated",
    EARLIER_VS_LATER: "earlier vs later (not yet treated)",
    LATER_VS_ALREADY_TREATED: "later vs already treated",
}


def event_study_plot(a: Analysis, lo: int = -6, hi: int = 12) -> Figure:
    """TWFE event-study coefficients against Callaway-Sant'Anna ATT(e) with both bands."""
    table = a.dynamic_table(lo, hi)
    e = table["event_time"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.fill_between(
        e, table["sup_lo"], table["sup_hi"], color="#2166ac", alpha=0.15, label="CS sup-t 95% band"
    )
    ax.fill_between(
        e,
        table["point_lo"],
        table["point_hi"],
        color="#2166ac",
        alpha=0.30,
        label="CS pointwise 95% CI",
    )
    ax.plot(e, table["att"], color="#2166ac", marker="o", ms=4, label="CS ATT(e)")
    ax.plot(e, table["twfe"], color="#b2182b", marker="s", ms=4, ls="--", label="TWFE event study")
    ax.plot(e, table["true"], color="black", lw=1.2, ls=":", label="true effect")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(-0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("months since self-checkout went in")
    ax.set_ylabel("effect on shrink (percentage points)")
    ax.set_title(f"Effect on shrink by months since rollout (control: {a.control})")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def bacon_scatter(result: BaconResult, twfe_coef: float | None = None) -> Figure:
    """Weight against 2x2 estimate for every comparison, coloured by comparison type."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for kind in COMPARISON_TYPES:
        part = result.table[result.table["type"] == kind]
        if part.empty:
            continue
        ax.scatter(
            part["weight"],
            part["estimate"],
            s=70,
            color=TYPE_COLOURS[kind],
            label=TYPE_LABELS[kind],
            edgecolor="white",
        )
    coef = result.twfe if twfe_coef is None else twfe_coef
    ax.axhline(coef, color="black", ls="--", lw=1, label=f"TWFE coefficient {coef:.3f}")
    ax.set_xlabel("weight in the TWFE coefficient")
    ax.set_ylabel("2x2 estimate (percentage points)")
    ax.set_title("Goodman-Bacon decomposition")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
