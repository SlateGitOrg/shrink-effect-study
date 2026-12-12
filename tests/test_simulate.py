import numpy as np
import pandas as pd

from shrink_effect_study.simulate import (
    N_MONTHS,
    N_STORES,
    month_label,
    simulate_rollout,
    true_att,
    true_effect,
)


def test_panel_is_balanced_with_expected_shape(noisy_panel):
    assert len(noisy_panel) == N_STORES * N_MONTHS == 5400
    counts = noisy_panel.groupby("store").size()
    assert counts.nunique() == 1 and counts.iloc[0] == 36
    assert not noisy_panel.duplicated(["store", "month"]).any()


def test_cohort_sizes_and_months(noisy_panel):
    per_store = noisy_panel.drop_duplicates("store")["cohort"].value_counts().to_dict()
    assert per_store == {7: 40, 16: 40, 25: 40, 0: 30}


def test_same_seed_is_identical_and_other_seed_differs():
    a, b = simulate_rollout(5), simulate_rollout(5)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["shrink"], simulate_rollout(6)["shrink"])


def test_calendar_labels_are_fixed():
    assert month_label(1) == "2023-01"
    assert month_label(12) == "2023-12"
    assert month_label(36) == "2025-12"


def test_true_effect_curve():
    e = np.array([-3, -1, 0, 1, 9, 11, 12, 29])
    expected = [0.0, 0.0, 0.06, 0.12, 0.60, 0.72, 0.72, 0.72]
    np.testing.assert_allclose(true_effect(e), expected, atol=1e-12)


def test_effect_column_follows_event_time(noisy_panel):
    treated = noisy_panel[noisy_panel["treated"] == 1]
    np.testing.assert_allclose(treated["effect"], true_effect(treated["event_time"]))
    assert (noisy_panel.loc[noisy_panel["treated"] == 0, "effect"] == 0).all()
    assert noisy_panel.loc[noisy_panel["cohort"] == 0, "event_time"].isna().all()


def test_true_average_treated_effect(clean_panel):
    assert abs(true_att(clean_panel) - 0.5314285714) < 1e-9


def test_noise_free_shrink_decomposes_exactly(clean_panel):
    """Without noise, a never-treated store is baseline + 0.01 t + season, nothing else."""
    never = clean_panel[clean_panel["cohort"] == 0]
    wide = never.pivot(index="store", columns="month", values="shrink")
    diffs = wide.diff(axis=1).iloc[:, 1:]
    # every store has the same month-to-month change
    assert np.ptp(diffs.to_numpy(), axis=0).max() < 1e-12
    change = diffs.iloc[0]
    assert abs(change[2] - 0.01) < 1e-12  # Jan -> Feb: trend only
    assert abs(change[12] - (0.01 + 0.25)) < 1e-12  # Nov -> Dec: December bump
    assert abs(change[13] - (0.01 - 0.25)) < 1e-12  # Dec -> Jan: bump removed
    assert abs(change[8] - (0.01 + 0.05)) < 1e-12  # Jul -> Aug
    assert abs(change[9] - (0.01 - 0.05)) < 1e-12  # Aug -> Sep


def test_baseline_distribution():
    p = simulate_rollout(3, noise=False)
    first = p[p["month"] == 1]
    # month 1 shrink is baseline + 0.01 for never and not-yet-treated stores
    base = first["shrink"] - 0.01
    assert abs(base.mean() - 1.6) < 0.07
    assert abs(base.std() - 0.35) < 0.06


def test_noise_is_ar1_with_documented_scale():
    resid = []
    for seed in range(20):
        noisy = simulate_rollout(seed)
        clean = simulate_rollout(seed, noise=False)
        resid.append((noisy["shrink"] - clean["shrink"]).to_numpy().reshape(N_STORES, N_MONTHS))
    r = np.concatenate(resid)
    assert abs(r.std() - 0.12) < 0.003
    lag = np.corrcoef(r[:, 1:].ravel(), r[:, :-1].ravel())[0, 1]
    assert abs(lag - 0.3) < 0.02


def test_pretrend_only_moves_last_cohort_before_adoption():
    base = simulate_rollout(4, noise=False)
    shifted = simulate_rollout(4, pretrend=True, noise=False)
    diff = (shifted["shrink"] - base["shrink"]).to_numpy().reshape(N_STORES, N_MONTHS)
    cohort = base["cohort"].to_numpy().reshape(N_STORES, N_MONTHS)[:, 0]
    assert np.abs(diff[cohort != 25]).max() == 0
    drift = diff[cohort == 25][0]
    assert np.abs(drift[:16]).max() == 0  # nothing before month 17
    np.testing.assert_allclose(drift[16:24], 0.03 * np.arange(1, 9), atol=1e-12)
    np.testing.assert_allclose(drift[24:], 0.24, atol=1e-12)  # level persists


def test_all_treated_drops_never_treated_stores():
    p = simulate_rollout(2, all_treated=True)
    assert p["store"].nunique() == 120 and (p["cohort"] != 0).all()
