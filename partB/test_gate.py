import json
import pytest
from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 2.0}
GOOD = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 10.0, "p95_ms": 3.0}

def cand(**kw):
    return {**GOOD, **kw}

def test_clear_improvement_promotes():
    out = decide(PROD, GOOD)
    assert out["promote"] is True
    assert set(out["criteria"]) == {"mae_gain", "p95_latency", "slice_rush", "slice_rain"}
    assert all(c["pass"] for c in out["criteria"].values())

@pytest.mark.parametrize("mae, ok", [(9.71, False),
                                     (9.70, True),
                                     (9.69, True),
                                     (10.5, False)])
def test_overall_gain_boundary(mae, ok):
    out = decide(PROD, cand(mae=mae))
    assert out["criteria"]["mae_gain"]["pass"] is ok and out["promote"] is ok

@pytest.mark.parametrize("p95, ok", [(9.99, True), (10.0, True), (10.01, False)])
def test_latency_boundary(p95, ok):
    out = decide(PROD, cand(p95_ms=p95))
    assert out["criteria"]["p95_latency"]["pass"] is ok and out["promote"] is ok

@pytest.mark.parametrize("slice_, prod_val", [("rush", 12.0), ("rain", 11.0)])
def test_slice_regression_boundary(slice_, prod_val):
    key = f"mae_{slice_}"
    just_inside = decide(PROD, cand(**{key: prod_val * 1.049}))
    just_outside = decide(PROD, cand(**{key: prod_val * 1.051}))
    assert just_inside["promote"] is True
    assert just_outside["promote"] is False and just_outside["criteria"][f"slice_{slice_}"]["pass"] is False
    assert just_outside["criteria"]["mae_gain"]["pass"] is True

def test_slice_regression_hidden_by_overall_gain():
    out = decide(PROD, cand(mae=7.0, mae_rain=13.2))
    assert out["criteria"]["mae_gain"]["pass"] and not out["criteria"]["slice_rain"]["pass"]
    assert out["promote"] is False

def test_every_failing_criterion_is_reported():
    out = decide(PROD, {"mae": 11.0, "mae_rush": 20.0, "mae_rain": 20.0, "p95_ms": 50.0})
    assert out["promote"] is False and not any(c["pass"] for c in out["criteria"].values())

def test_custom_thresholds_are_used():
    assert decide(PROD, GOOD)["promote"] is True
    assert decide(PROD, GOOD, min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, GOOD, max_p95_ms=2.5)["promote"] is False
    assert decide(PROD, cand(mae_rush=13.0), max_slice_regression=0.10)["promote"] is True

def test_output_is_json_serialisable_and_pure():
    prod, c = dict(PROD), dict(GOOD)
    out = decide(prod, c)
    json.dumps(out)
    assert prod == PROD and c == GOOD
    assert decide(prod, c) == out
