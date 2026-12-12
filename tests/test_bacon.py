import numpy as np
import pytest

from shrink_effect_study.bacon import (
    EARLIER_VS_LATER,
    LATER_VS_ALREADY_TREATED,
    TREATED_VS_NEVER,
    bacon_decompose,
    treatment_variance,
)
from shrink_effect_study.simulate import simulate_rollout, true_att
from shrink_effect_study.twfe import static_twfe

from .conftest import make_panel


@pytest.fixture(scope="module")
def fixture_panel():
    """One early store (month 3), one late store (month 5) and one never-treated store."""
    y = np.array(
        [
            [0, 0, 1, 2, 3, 4],  # early: effect grows after month 3
            [0, 0, 0, 0, 1, 1],  # late
            [0, 0, 0, 0, 0, 0],  # never
        ],
        dtype=float,
    )
    return make_panel(y, np.array([3, 5, 0]))


def row(table, kind, treated):
    part = table[(table["type"] == kind) & (table["treated_group"] == treated)]
    assert len(part) == 1
    return part.iloc[0]


def test_hand_fixture_estimates_and_weights(fixture_panel):
    """Hand arithmetic: T = 6, each store has share 1/3, treated share of months 2/3 and 1/3.

    early vs never:   (2.5 - 0) - (0 - 0)                     = 2.5, raw weight 2/81
    late vs never:    (1 - 0) - 0                             = 1.0, raw weight 2/81
    early vs later:   months 1-4, (1.5 - 0) - 0               = 1.5, raw weight 1/81
    later vs already: months 3-6, (1 - 0) - (3.5 - 1.5)       = -1.0, raw weight 1/81
    """
    res = bacon_decompose(fixture_panel)
    t = res.table
    assert len(t) == 4
    expected = [
        (TREATED_VS_NEVER, 3, 2.5, 2 / 6),
        (TREATED_VS_NEVER, 5, 1.0, 2 / 6),
        (EARLIER_VS_LATER, 3, 1.5, 1 / 6),
        (LATER_VS_ALREADY_TREATED, 5, -1.0, 1 / 6),
    ]
    for kind, group, est, weight in expected:
        r = row(t, kind, group)
        assert abs(r["estimate"] - est) < 1e-12
        assert abs(r["weight"] - weight) < 1e-12
    assert abs(res.raw_weight_sum - 6 / 81) < 1e-12
    assert abs(res.twfe - 1.25) < 1e-12  # (2.5 + 1) / 3 + 1.5 / 6 - 1 / 6


def test_hand_fixture_matches_regression(fixture_panel):
    assert abs(static_twfe(fixture_panel).coef - 1.25) < 1e-12


def test_default_panel_identity(clean_panel, noisy_panel):
    for panel in (clean_panel, noisy_panel):
        res = bacon_decompose(panel)
        assert abs(res.table["weight"].sum() - 1.0) < 1e-10
        assert abs(res.twfe - static_twfe(panel).coef) < 1e-8
        assert (res.table["weight"] > 0).all()
        assert len(res.table) == 9  # 3 vs never + 3 earlier-vs-later + 3 later-vs-already


def test_raw_weights_add_up_to_treatment_variance(clean_panel):
    res = bacon_decompose(clean_panel)
    assert abs(res.raw_weight_sum - treatment_variance(clean_panel)) < 1e-12


def random_panel(seed: int):
    rng = np.random.default_rng(seed)
    n_groups = int(rng.integers(2, 5))
    months = int(rng.integers(8, 20))
    adopt = rng.choice(np.arange(2, months), size=n_groups, replace=False)
    sizes = rng.integers(2, 12, size=n_groups)
    cohort = np.repeat(adopt, sizes)
    if seed % 2 == 0:  # half of the panels have a never-treated group
        cohort = np.concatenate([cohort, np.zeros(int(rng.integers(2, 9)), dtype=int)])
    y = rng.normal(size=(len(cohort), months)) + rng.normal(size=(len(cohort), 1))
    return make_panel(y, cohort)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_identity_on_random_balanced_panels(seed):
    panel = random_panel(seed)
    res = bacon_decompose(panel)
    assert abs(res.table["weight"].sum() - 1.0) < 1e-10
    assert abs(res.twfe - static_twfe(panel).coef) < 1e-8
    assert abs(res.raw_weight_sum - treatment_variance(panel)) < 1e-12


def test_later_vs_already_treated_drags_the_estimate_down(noisy_panel):
    by = bacon_decompose(noisy_panel).by_type().set_index("type")
    assert abs(by["weight_share"].sum() - 1.0) < 1e-10
    assert by.loc[LATER_VS_ALREADY_TREATED, "mean_estimate"] < 0.25
    assert by.loc[TREATED_VS_NEVER, "mean_estimate"] > 0.45
    assert by.loc[LATER_VS_ALREADY_TREATED, "weight_share"] > 0.3


def test_all_treated_panel_leans_on_already_treated_controls():
    panel = simulate_rollout(11, all_treated=True)
    res = bacon_decompose(panel)
    by = res.by_type().set_index("type")
    assert by.loc[TREATED_VS_NEVER, "count"] == 0
    assert by.loc[LATER_VS_ALREADY_TREATED, "weight_share"] >= 0.25
    assert by.loc[LATER_VS_ALREADY_TREATED, "mean_estimate"] < 0.5 * true_att(panel)
    assert abs(res.twfe - static_twfe(panel).coef) < 1e-8


def test_cohort_without_pre_period_is_rejected():
    y = np.zeros((4, 5))
    with pytest.raises(ValueError, match="pre-treatment"):
        bacon_decompose(make_panel(y, np.array([1, 3, 0, 0])))
