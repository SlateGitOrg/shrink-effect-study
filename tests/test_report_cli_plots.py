import re

import matplotlib
import numpy as np
import pytest

from shrink_effect_study.cli import build_parser, main
from shrink_effect_study.plots import bacon_scatter, event_study_plot
from shrink_effect_study.report import analyze, format_report

matplotlib.use("Agg")


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"[ \t]+", " ", text)


def test_dynamic_table_has_every_row_and_a_zero_reference(analysis_11):
    t = analysis_11.dynamic_table()
    assert list(t["event_time"]) == list(range(-6, 13))
    ref = t[t["event_time"] == -1].iloc[0]
    assert ref["att"] == 0 and ref["sup_lo"] == 0 and ref["sup_hi"] == 0
    post = t[t["event_time"] >= 0]
    assert (post["sup_hi"] >= post["point_hi"]).all()
    assert (post["sup_lo"] <= post["point_lo"]).all()


def test_analysis_headline_numbers(analysis_11):
    a = analysis_11
    assert abs(a.simple.estimate[0] - a.true_att) < 0.05
    assert a.twfe.coef < 0.75 * a.true_att
    assert abs(a.bacon.twfe - a.twfe.coef) < 1e-8
    assert a.pretrend_test.p_value > 0.05


def test_format_report_contents(analysis_11):
    text = clean(format_report(analysis_11))
    assert "seed=11 control=not_yet" in text
    assert "later_vs_already_treated" in text
    assert "Pre-trend Wald test on 42" in text
    raw = analysis_11.bacon.raw_weight_sum
    assert f"raw weights sum to {raw:.6f} = variance of the demeaned treatment {raw:.6f}" in text
    assert text.count("\n") > 30
    rows = [ln for ln in text.splitlines() if re.match(r"^ *-?\d+ +\d", ln)]
    assert len(rows) == 19  # e = -6 .. 12


def test_cli_report_runs_and_is_deterministic(capsys):
    assert main(["report", "--seed", "11", "--boot", "99"]) == 0
    first = clean(capsys.readouterr().out)
    assert main(["report", "--seed", "11", "--boot", "99"]) == 0
    assert clean(capsys.readouterr().out) == first
    assert "CS simple ATT" in first and "TWFE static coefficient" in first


def test_cli_pretrend_flag_is_flagged_by_the_test(capsys):
    main(["report", "--seed", "11", "--pretrend", "--control", "never", "--boot", "99"])
    out = clean(capsys.readouterr().out)
    assert "pretrend=True" in out and "control=never" in out
    p = float(re.search(r"p = ([0-9.]+)", out).group(1))
    assert p < 0.01


def test_cli_rejects_bad_control():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["report", "--control", "always"])


def test_event_study_plot_draws_the_series(analysis_11):
    fig = event_study_plot(analysis_11)
    ax = fig.axes[0]
    labels = [ln.get_label() for ln in ax.lines]
    assert "CS ATT(e)" in labels and "TWFE event study" in labels
    cs = next(ln for ln in ax.lines if ln.get_label() == "CS ATT(e)")
    np.testing.assert_allclose(cs.get_ydata(), analysis_11.dynamic_table()["att"])
    assert len(ax.collections) == 2  # pointwise and sup-t bands


def test_bacon_scatter_has_one_point_per_comparison(analysis_11):
    fig = bacon_scatter(analysis_11.bacon)
    ax = fig.axes[0]
    points = sum(len(c.get_offsets()) for c in ax.collections)
    assert points == 9
    assert len(ax.collections) == 3  # one colour per comparison type


def test_analyze_pretrend_variant_is_rejected_by_the_test():
    a = analyze(seed=11, control="never", pretrend=True, n_boot=99)
    assert a.pretrend_test.p_value < 0.01
