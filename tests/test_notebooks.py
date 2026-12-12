"""Run every notebook headlessly and check its summary JSON against the package."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from shrink_effect_study.attgt import aggregate_dynamic, aggregate_simple, estimate_attgt
from shrink_effect_study.bacon import bacon_decompose
from shrink_effect_study.inference import bootstrap_bands, pretrend_wald
from shrink_effect_study.simulate import simulate_rollout, true_att
from shrink_effect_study.twfe import static_twfe

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
SEED = 11


def test_there_are_three_notebooks():
    assert [p.name for p in NOTEBOOKS] == [
        "01_did_self_checkout_raise_shrink.ipynb",
        "02_why_the_fixed_effects_regression_understated_it.ipynb",
        "03_are_the_comparison_stores_credible.ipynb",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_committed_notebook_has_no_outputs_and_ends_with_a_summary_cell(path):
    nb = nbformat.read(path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell.outputs == [], f"{path.name} has committed outputs"
        assert cell.execution_count is None
    assert nb.cells[-1].cell_type == "code"
    assert "summary" in nb.cells[-1].metadata.get("tags", [])
    assert sum("summary" in c.metadata.get("tags", []) for c in nb.cells) == 1


def run_summary(path: Path) -> tuple[dict, float]:
    os.environ["JUPYTER_PLATFORM_DIRS"] = "1"
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    start = time.perf_counter()
    client.execute()
    elapsed = time.perf_counter() - start
    cell = next(c for c in nb.cells if "summary" in c.metadata.get("tags", []))
    text = "".join(o["text"] for o in cell.outputs if o.get("output_type") == "stream")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    json_lines = [ln for ln in lines if ln.startswith("{")]
    assert len(json_lines) == 1
    return json.loads(json_lines[0]), elapsed


@pytest.fixture(scope="module")
def summaries():
    out = {}
    for path in NOTEBOOKS:
        summary, elapsed = run_summary(path)
        assert elapsed < 120
        out[path.name[:2]] = summary
    return out


def test_notebook_1_summary_matches_the_package(summaries):
    s = summaries["01"]
    panel = simulate_rollout(SEED)
    gt = estimate_attgt(panel, "not_yet")
    bands = bootstrap_bands(aggregate_dynamic(gt), n_boot=999, seed=SEED)
    at = {int(e): i for i, e in enumerate(bands.labels)}
    assert s["seed"] == SEED
    assert s["true_att"] == pytest.approx(true_att(panel), abs=1e-6)
    assert s["cs_simple_att"] == pytest.approx(aggregate_simple(gt).estimate[0], abs=1e-6)
    for e in (0, 5, 11):
        assert s[f"att_e{e}"] == pytest.approx(bands.estimate[at[e]], abs=1e-6)
    assert s["sup_t_critical_value"] == pytest.approx(bands.critical_value, abs=1e-6)
    assert abs(s["cs_simple_att"] - s["true_att"]) < 0.05


def test_notebook_2_summary_matches_the_package(summaries):
    s = summaries["02"]
    panel = simulate_rollout(SEED)
    twfe = static_twfe(panel).coef
    by = bacon_decompose(panel).by_type().set_index("type")
    timing_only = simulate_rollout(SEED, all_treated=True)
    assert s["twfe"] == pytest.approx(twfe, abs=1e-6)
    assert s["twfe_to_true"] == pytest.approx(twfe / true_att(panel), abs=1e-6)
    assert s["twfe_to_true"] < 0.75
    assert s["later_vs_already_weight"] == pytest.approx(
        by.loc["later_vs_already_treated", "weight_share"], abs=1e-6
    )
    assert s["later_vs_already_mean"] == pytest.approx(
        by.loc["later_vs_already_treated", "mean_estimate"], abs=1e-6
    )
    assert s["twfe_timing_only"] == pytest.approx(static_twfe(timing_only).coef, abs=1e-6)
    assert s["later_vs_already_weight_timing_only"] >= 0.25
    assert s["weights_sum"] == pytest.approx(1.0, abs=1e-6)


def test_notebook_3_summary_matches_the_package(summaries):
    s = summaries["03"]
    good, bad = simulate_rollout(SEED), simulate_rollout(SEED, pretrend=True)
    never, not_yet = estimate_attgt(good, "never"), estimate_attgt(good, "not_yet")
    assert s["pretrend_p_never"] == pytest.approx(pretrend_wald(never).p_value, abs=1e-6)
    assert s["pretrend_p_not_yet"] == pytest.approx(pretrend_wald(not_yet).p_value, abs=1e-6)
    p_bad = pretrend_wald(estimate_attgt(bad, "never")).p_value
    assert s["pretrend_p_drifting"] == pytest.approx(p_bad, abs=1e-6)
    a, b = (
        dict(zip(d.labels, d.estimate, strict=True))
        for d in (aggregate_dynamic(never), aggregate_dynamic(not_yet))
    )
    gap = max(abs(a[e] - b[e]) for e in range(12))
    assert s["max_gap_never_vs_not_yet"] == pytest.approx(gap, abs=1e-6)
    assert s["max_gap_never_vs_not_yet"] < 0.06
    assert s["pretrend_caught"] is True
