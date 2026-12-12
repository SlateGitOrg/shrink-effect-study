import numpy as np
import pytest

from shrink_effect_study.attgt import aggregate_dynamic, aggregate_simple, estimate_attgt
from shrink_effect_study.inference import bootstrap_bands, mammen_weights, pretrend_wald
from shrink_effect_study.simulate import simulate_rollout


def test_mammen_weights_have_mean_zero_variance_one_and_skew_one():
    w = mammen_weights(np.random.default_rng(0), 400, 1000).ravel()
    assert abs(w.mean()) < 0.01
    assert abs(w.var() - 1.0) < 0.01
    assert abs((w**3).mean() - 1.0) < 0.05
    assert set(np.round(np.unique(w), 6)) == {-0.618034, 1.618034}


@pytest.fixture(scope="module")
def dynamic_not_yet(noisy_panel):
    return aggregate_dynamic(estimate_attgt(noisy_panel, "not_yet"))


def test_same_seed_gives_identical_bands(dynamic_not_yet):
    a = bootstrap_bands(dynamic_not_yet, n_boot=300, seed=5)
    b = bootstrap_bands(dynamic_not_yet, n_boot=300, seed=5)
    np.testing.assert_array_equal(a.simultaneous_lo, b.simultaneous_lo)
    np.testing.assert_array_equal(a.simultaneous_hi, b.simultaneous_hi)
    assert a.critical_value == b.critical_value
    c = bootstrap_bands(dynamic_not_yet, n_boot=300, seed=6)
    assert not np.array_equal(a.simultaneous_lo, c.simultaneous_lo)


def test_sup_t_critical_value_is_between_pointwise_and_four(dynamic_not_yet):
    b = bootstrap_bands(dynamic_not_yet, n_boot=999, seed=11)
    assert 1.96 <= b.critical_value <= 4.0
    assert b.critical_value > 2.5  # many event times: far above the pointwise 1.96
    assert (b.simultaneous_hi - b.simultaneous_lo > b.pointwise_hi - b.pointwise_lo).all()
    mid = (b.simultaneous_hi + b.simultaneous_lo) / 2
    np.testing.assert_allclose(mid, b.estimate, atol=1e-12)


def test_bootstrap_se_is_close_to_the_analytic_influence_function_se(dynamic_not_yet):
    b = bootstrap_bands(dynamic_not_yet, n_boot=999, seed=1)
    ratio = b.se / dynamic_not_yet.se
    assert 0.85 < np.median(ratio) < 1.15


def test_pointwise_interval_at_e11_covers_the_true_effect(dynamic_not_yet):
    b = bootstrap_bands(dynamic_not_yet, n_boot=999, seed=11)
    i = list(b.labels).index(11)
    assert b.pointwise_lo[i] <= 0.72 <= b.pointwise_hi[i]


def test_simple_att_band_is_a_single_interval(noisy_panel):
    b = bootstrap_bands(aggregate_simple(estimate_attgt(noisy_panel, "never")), n_boot=299, seed=2)
    assert len(b.estimate) == 1
    assert b.pointwise_lo[0] < b.estimate[0] < b.pointwise_hi[0]
    assert b.pointwise_hi[0] - b.pointwise_lo[0] < 0.15


@pytest.mark.parametrize("control", ["never", "not_yet"])
def test_pretrend_test_passes_on_the_clean_panel(noisy_panel, control):
    res = pretrend_wald(estimate_attgt(noisy_panel, control))
    assert res.p_value > 0.05
    assert res.n_cells == 42


@pytest.mark.parametrize("control", ["never", "not_yet"])
def test_pretrend_test_catches_the_injected_pretrend(control):
    panel = simulate_rollout(11, pretrend=True)
    res = pretrend_wald(estimate_attgt(panel, control))
    assert res.p_value < 0.01


def _rejection_rate(seeds, pretrend):
    p = [
        pretrend_wald(
            estimate_attgt(simulate_rollout(s, pretrend=pretrend), "never"), n_boot=299
        ).p_value
        for s in seeds
    ]
    return float(np.mean(np.array(p) < 0.05))


def test_pretrend_test_size_is_near_nominal():
    # 250 clean panels: Monte Carlo se is about 0.014 at 5%; scripts/pretrend_calibration.py
    # reports 0.069 over 1000 panels, so the band below is a calibration check, not a formality.
    rate = _rejection_rate(range(5000, 5250), pretrend=False)
    assert 0.02 <= rate <= 0.10


def test_pretrend_test_power_over_several_seeds():
    assert _rejection_rate(range(7000, 7060), pretrend=True) >= 0.95


def test_pretrend_test_uses_every_pre_cell_and_is_seeded(noisy_panel):
    gt = estimate_attgt(noisy_panel, "never")
    res = pretrend_wald(gt)
    assert res.n_cells == 42 == len(gt.pre.cells)
    assert pretrend_wald(gt) == res
    assert pretrend_wald(gt, seed=1).p_value != res.p_value


@pytest.mark.parametrize("control", ["not_yet", "never"])
def test_bootstrap_se_tracks_the_analytic_se(noisy_panel, control):
    """The IQR-based bootstrap se and the influence-function se estimate the same quantity."""
    agg = aggregate_dynamic(estimate_attgt(noisy_panel, control))
    ratio = bootstrap_bands(agg, n_boot=999, seed=11).se / agg.se
    assert ((ratio > 0.85) & (ratio < 1.15)).all(), ratio
