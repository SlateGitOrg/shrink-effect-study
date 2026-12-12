import numpy as np
import pytest

from shrink_effect_study.attgt import (
    aggregate_by_calendar,
    aggregate_by_cohort,
    aggregate_dynamic,
    aggregate_simple,
    estimate_attgt,
)
from shrink_effect_study.simulate import simulate_rollout, true_att, true_effect
from shrink_effect_study.twfe import static_twfe

from .conftest import make_panel


@pytest.fixture(scope="module")
def hand_panel():
    """Early store (month 3), late store (month 5), never-treated store; six months."""
    y = np.array(
        [
            [0, 0, 1, 2, 3, 4],
            [0, 0, 1, 2, 3, 3],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    return make_panel(y, np.array([3, 5, 0]))


def cell(gt, g, t):
    part = gt.cells[(gt.cells["g"] == g) & (gt.cells["t"] == t)]
    assert len(part) == 1, (g, t)
    return part.iloc[0]


def test_hand_values_against_never_treated(hand_panel):
    gt = estimate_attgt(hand_panel, "never")
    # base month for g = 3 is month 2, for g = 5 month 4; the never-treated store is flat at 0
    expected = {
        (3, 1): 0.0,
        (3, 3): 1.0,
        (3, 4): 2.0,
        (3, 5): 3.0,
        (3, 6): 4.0,
        (5, 1): -2.0,
        (5, 2): -2.0,
        (5, 3): -1.0,
        (5, 5): 1.0,
        (5, 6): 1.0,
    }
    for (g, t), value in expected.items():
        assert abs(cell(gt, g, t)["att"] - value) < 1e-12
    assert len(gt.cells) == 5 + 5  # month g-1 is the omitted base month
    assert (3, 2) not in set(zip(gt.cells["g"], gt.cells["t"], strict=True))


def test_not_yet_controls_use_stores_that_are_still_untreated(hand_panel):
    gt = estimate_attgt(hand_panel, "not_yet")
    # ATT(3, 3): controls are the late store (change 1) and the never store (change 0): 1 - 0.5
    assert abs(cell(gt, 3, 3)["att"] - 0.5) < 1e-12
    assert cell(gt, 3, 3)["n_control"] == 2
    # ATT(3, 4): the late store is untreated until month 5; its change from month 2 is 2: 2 - 1
    assert abs(cell(gt, 3, 4)["att"] - 1.0) < 1e-12
    # ATT(3, 5): the late store is treated by month 5, so only the never store controls: 3 - 0
    assert abs(cell(gt, 3, 5)["att"] - 3.0) < 1e-12
    assert cell(gt, 3, 5)["n_control"] == 1
    # the early store is already treated and is never a control for the late cohort
    assert cell(gt, 5, 5)["n_control"] == 1 and abs(cell(gt, 5, 5)["att"] - 1.0) < 1e-12


def test_constant_effect_is_recovered_exactly_by_both_estimators():
    rng = np.random.default_rng(3)
    cohort = np.repeat([4, 8, 0], 10)
    months = np.arange(1, 13)
    d = (cohort[:, None] != 0) & (months[None, :] >= cohort[:, None])
    y = rng.normal(size=(30, 1)) + 0.2 * months[None, :] + 1.0 * d
    panel = make_panel(y, cohort)
    assert abs(static_twfe(panel).coef - 1.0) < 1e-10
    for control in ("never", "not_yet"):
        gt = estimate_attgt(panel, control)
        assert abs(aggregate_simple(gt).estimate[0] - 1.0) < 1e-10


@pytest.mark.parametrize("control", ["never", "not_yet"])
def test_noise_free_dynamic_path_equals_the_truth(clean_panel, control):
    dyn = aggregate_dynamic(estimate_attgt(clean_panel, control))
    np.testing.assert_allclose(dyn.estimate, true_effect(dyn.labels), atol=1e-10)
    assert dyn.labels.min() == -24 and dyn.labels.max() == 29
    assert -1 not in dyn.labels
    assert (
        abs(aggregate_simple(estimate_attgt(clean_panel, control)).estimate[0] - 0.53142857) < 1e-8
    )


def test_noise_free_cohort_and_calendar_aggregations(clean_panel):
    gt = estimate_attgt(clean_panel, "not_yet")
    by_cohort = aggregate_by_cohort(gt)
    # cohort g is observed for 37 - g months, e = 0..36-g, true effect min(0.06 (e + 1), 0.72)
    for g, est in zip(by_cohort.labels, by_cohort.estimate, strict=True):
        assert abs(est - true_effect(np.arange(0, 37 - g)).mean()) < 1e-10
    by_month = aggregate_by_calendar(gt)
    assert by_month.labels.min() == 7 and by_month.labels.max() == 36
    assert abs(by_month.estimate[0] - 0.06) < 1e-10  # month 7: only cohort 1, e = 0
    # month 25: cohorts at e = 18, 9, 0 with equal sizes
    i = list(by_month.labels).index(25)
    assert abs(by_month.estimate[i] - np.mean([0.72, 0.60, 0.06])) < 1e-10


def test_seed_11_simple_att_is_close_to_truth_and_twfe_is_not(noisy_panel):
    truth = true_att(noisy_panel)
    for control in ("never", "not_yet"):
        est = aggregate_simple(estimate_attgt(noisy_panel, control)).estimate[0]
        assert abs(est - truth) < 0.05
    assert static_twfe(noisy_panel).coef < 0.75 * truth


def test_never_and_not_yet_controls_agree_on_the_early_dynamic_path(noisy_panel):
    never = aggregate_dynamic(estimate_attgt(noisy_panel, "never"))
    not_yet = aggregate_dynamic(estimate_attgt(noisy_panel, "not_yet"))
    a = dict(zip(never.labels, never.estimate, strict=True))
    b = dict(zip(not_yet.labels, not_yet.estimate, strict=True))
    gaps = [abs(a[e] - b[e]) for e in range(12)]
    assert max(gaps) < 0.06


def test_influence_functions_reproduce_the_two_sample_standard_error_with_small_sample_correction(
    noisy_panel,
):
    gt = estimate_attgt(noisy_panel, "never")
    c = gt.cells.iloc[10]
    g, t = int(c["g"]), int(c["t"])
    sub = noisy_panel
    y = sub.pivot(index="store", columns="month", values="shrink")
    cohort = sub.drop_duplicates("store").set_index("store")["cohort"].reindex(y.index)
    delta = y[t] - y[g - 1]
    treated, ctrl = delta[cohort == g], delta[cohort == 0]
    expected_se = np.sqrt(treated.var(ddof=1) / len(treated) + ctrl.var(ddof=1) / len(ctrl))
    psi = gt.psi[10]
    assert abs(psi.mean()) < 1e-12
    assert abs(np.sqrt((psi**2).sum()) / len(psi) - expected_se) < 1e-12
    assert abs(c["att"] - (treated.mean() - ctrl.mean())) < 1e-12


def test_aggregation_influence_is_the_weighted_sum_of_cells(noisy_panel):
    gt = estimate_attgt(noisy_panel, "not_yet")
    dyn = aggregate_dynamic(gt)
    j = list(dyn.labels).index(5)
    rows = np.flatnonzero((gt.cells["event_time"] == 5).to_numpy())
    np.testing.assert_allclose(dyn.psi[j], gt.psi[rows].mean(axis=0), atol=1e-12)  # equal sizes
    assert abs(dyn.estimate[j] - gt.cells.loc[rows, "att"].mean()) < 1e-12
    assert (dyn.se > 0).all()


def test_pre_and_post_views_split_the_cells(noisy_panel):
    gt = estimate_attgt(noisy_panel, "never")
    assert len(gt.pre.cells) == 5 + 14 + 23
    assert len(gt.post.cells) == 30 + 21 + 12
    assert (gt.pre.cells["event_time"] < -1).all() and (gt.post.cells["event_time"] >= 0).all()


def test_all_treated_not_yet_still_identifies_every_cell_but_the_last_cohort_post():
    gt = estimate_attgt(simulate_rollout(11, all_treated=True), "not_yet")
    last_post = gt.cells[(gt.cells["g"] == 25) & (gt.cells["event_time"] >= 0)]
    assert last_post.empty  # nobody is left to compare against
    assert not gt.cells[(gt.cells["g"] == 7) & (gt.cells["event_time"] >= 0)].empty


def test_never_control_without_never_treated_stores_raises():
    with pytest.raises(ValueError, match="never"):
        estimate_attgt(simulate_rollout(1, all_treated=True), "never")


def test_unknown_control_raises(noisy_panel):
    with pytest.raises(ValueError, match="control"):
        estimate_attgt(noisy_panel, "everyone")
