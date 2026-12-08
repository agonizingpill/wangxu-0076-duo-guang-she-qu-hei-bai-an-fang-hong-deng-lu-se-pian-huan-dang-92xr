"""Regression tests for the conservative fog gate and the low-green edge cohort."""
import time

import pytest

from domain.fog_gate import FOG_LIMIT, FogCalibration
from domain.principal_response import assess


def _synthetic_reference(paper_class="vc_rc", n=64, seed=76102):
    """Mirror the classroom data law used by domain.seed."""
    from random import Random

    rng = Random(seed)
    level = 1.0 if paper_class == "vc_rc" else 0.76
    rows = []
    for index in range(n):
        leak = rng.uniform(0.08, 2.7)
        blue = round(leak + rng.uniform(0.01, 0.08), 4)
        green = round(0.65 * leak + rng.uniform(0.07, 0.24), 4)
        red = round(rng.uniform(1.0, 5.8), 4)
        minutes = (4, 6, 8, 10)[index % 4]
        fog = round(max(0.0, level * minutes * (0.006 * blue + 0.002 * green
                                                + 0.00035 * red)
                         + rng.uniform(-0.002, 0.002)), 5)
        rows.append({"sample_ref": f"t-{paper_class}-{index:02d}",
                     "paper_class": paper_class, "blue": blue, "green": green,
                     "red": red, "minutes": minutes, "measured_fog": fog})
    return rows


@pytest.fixture(scope="module")
def calibration():
    return FogCalibration("vc_rc", _synthetic_reference())


def _trap_point():
    # Boundary order whose green channel reads far below the blue-implied level;
    # the witness strip (true law) develops ~0.056 fog.
    return {"blue": 1.10, "green": 0.30, "red": 3.0, "minutes": 10}


def _safe_point():
    return {"blue": 0.30, "green": 0.22, "red": 2.0, "minutes": 6}


def test_clear_safe_order_is_ready(calibration):
    score = calibration.score_one(_safe_point())
    assert score.in_range
    assert score.finding == "ready"
    assert score.upper_fog <= FOG_LIMIT
    assert score.predicted_fog < 0.03


def test_low_green_boundary_trap_is_held(calibration):
    score = calibration.score_one(_trap_point())
    assert score.finding == "hold"
    assert score.upper_fog > FOG_LIMIT
    assert score.green_deficit > 0.1
    assert score.green_allowance > 0.01


def test_gate_is_monotone_in_exposure(calibration):
    low = calibration.score_one({"blue": 0.6, "green": 0.5, "red": 3.0, "minutes": 4})
    high = calibration.score_one({"blue": 0.6, "green": 0.5, "red": 3.0, "minutes": 10})
    assert high.upper_fog > low.upper_fog
    assert high.predicted_fog > low.predicted_fog


def test_bulk_scoring_matches_single_and_is_fast(calibration):
    points = [_safe_point(), _trap_point(),
              {"blue": 0.8, "green": 0.6, "red": 4.0, "minutes": 8}] * 167
    assert len(points) == 501
    started = time.perf_counter()
    scores = calibration.score_many(points)
    elapsed = time.perf_counter() - started
    assert len(scores) == 501
    single = calibration.score_one(points[0])
    assert scores[0].upper_fog == single.upper_fog
    assert elapsed < 2.0  # well above the 125 orders/s batch requirement


def test_assess_keeps_contract_and_uses_conservative_rule():
    history = _synthetic_reference()
    result = assess(history, _safe_point())
    for key in ("method", "sample_count", "training_sha256", "explained_variance_ratio",
                "training_rmse", "predicted_fog", "finding", "upper_fog", "rule_version"):
        assert key in result
    assert result["method"] == "principal_component_regression"
    assert result["finding"] == "ready"

    trap = assess(history, _trap_point())
    assert trap["finding"] == "hold"
    assert trap["upper_fog"] > 0.05


def test_assess_requires_minimum_history():
    with pytest.raises(Exception):
        assess(_synthetic_reference(n=10), _safe_point())
