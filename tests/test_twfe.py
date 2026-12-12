import numpy as np
import pytest

from shrink_effect_study.panel import to_wide
from shrink_effect_study.simulate import simulate_rollout
from shrink_effect_study.twfe import event_study_twfe, event_time_dummies, static_twfe

from .conftest import make_panel


def dummy_regression(w, extra):
    """Reference estimate: full OLS with explicit store and month dummies."""
    n, t = w.y.shape
    store = np.kron(np.eye(n), np.ones((t, 1)))
    month = np.kron(np.ones((n, 1)), np.eye(t))
    x = np.hstack([extra, store, month[:, 1:]])
    beta = np.linalg.lstsq(x, w.y.reshape(-1), rcond=None)[0]
    return beta[: extra.shape[1]]


@pytest.fixture(scope="module")
def small_wide():
    rng = np.random.default_rng(0)
    cohort = np.array([3, 3, 5, 5, 0, 0, 4, 0])
    y = rng.normal(size=(8, 8))
    return to_wide(make_panel(y, cohort))


def test_static_coefficient_matches_dummy_variable_ols(small_wide):
    expected = dummy_regression(small_wide, small_wide.d.reshape(-1, 1))[0]
    assert abs(static_twfe(small_wide).coef - expected) < 1e-10


def test_constant_effect_recovered_exactly():
    rng = np.random.default_rng(2)
    n, t = 30, 12
    cohort = np.repeat([4, 8, 0], 10)
    months = np.arange(1, t + 1)
    d = (cohort[:, None] != 0) & (months[None, :] >= cohort[:, None])
    y = rng.normal(size=(n, 1)) + 0.1 * months[None, :] + 1.0 * d
    res = static_twfe(make_panel(y, cohort))
    assert abs(res.coef - 1.0) < 1e-10


def test_noise_free_default_design_is_biased_down(clean_panel):
    res = static_twfe(clean_panel)
    assert abs(res.coef - 0.3275) < 1e-3
    assert res.n_stores == 150 and res.n_obs == 5400


def test_dropping_never_treated_stores_lowers_it_further():
    res = static_twfe(simulate_rollout(11, noise=False, all_treated=True))
    assert abs(res.coef - 0.208) < 1e-3


def test_cluster_se_matches_hand_sandwich(small_wide):
    """Store-clustered SE for one regressor: sqrt(sum_i (sum_t x_it u_it)^2) / sum x^2."""
    w = small_wide
    res = static_twfe(w)
    from shrink_effect_study.panel import two_way_demean

    x, y = two_way_demean(w.d), two_way_demean(w.y)
    u = y - res.coef * x
    n = y.shape[0]
    meat = ((x * u).sum(axis=1) ** 2).sum()
    scale = n / (n - 1)  # one regressor: the (N - 1) / (N - k) factor is 1
    expected = np.sqrt(scale * meat) / (x**2).sum()
    assert abs(res.se - expected) < 1e-12
    lo, hi = res.ci95
    assert lo < res.coef < hi


def test_event_time_dummies_bin_the_endpoints(small_wide):
    cube, levels = event_time_dummies(small_wide, lo=-2, hi=3)
    assert list(levels) == [-2, 0, 1, 2, 3]
    cohort = small_wide.cohort
    store = int(np.flatnonzero(cohort == 3)[0])  # first treated in month 3
    # months 1..8 -> e = -2..5; e=-2 sits in the -2 bin, e >= 3 all in the 3 bin
    hot = [levels[cube[store, m].argmax()] if cube[store, m].any() else None for m in range(8)]
    assert hot == [-2, None, 0, 1, 2, 3, 3, 3]
    never = int(np.flatnonzero(cohort == 0)[0])
    assert cube[never].sum() == 0


def test_event_study_matches_dummy_variable_ols(small_wide):
    cube, levels = event_time_dummies(small_wide, lo=-2, hi=3)
    extra = cube.reshape(-1, cube.shape[2])
    expected = dummy_regression(small_wide, extra)
    es = event_study_twfe(small_wide, lo=-2, hi=3)
    np.testing.assert_allclose(es.coef, expected, atol=1e-9)
    assert list(es.event_time) == list(levels)
    assert (es.se > 0).all()


def test_event_study_requires_valid_window(small_wide):
    with pytest.raises(ValueError):
        event_study_twfe(small_wide, lo=0, hi=3)


def test_unbalanced_panel_is_rejected(clean_panel):
    with pytest.raises(ValueError, match="balanced"):
        static_twfe(clean_panel.iloc[1:])


def test_non_absorbing_treatment_is_rejected(clean_panel):
    bad = clean_panel.copy()
    bad.loc[bad.index[10], "treated"] = 1
    with pytest.raises(ValueError, match="switch on once"):
        static_twfe(bad)
