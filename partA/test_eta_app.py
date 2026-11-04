import re
import pytest
from fastapi.testclient import TestClient
import eta_app

URL = "/v1/models/eta:predict"
GOOD = {"distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2, "traffic_index": 0.6, "rain": 1, "weight_kg": 7.5}

@pytest.fixture
def client():
    return TestClient(eta_app.app)

def post(client, rows, **kw):
    return client.post(URL, json={"instances": rows}, **kw)

def test_valid_request(client):
    r = post(client, [GOOD])
    assert r.status_code == 200
    j = r.json()
    assert j["model_version"] == eta_app.VERSION and len(j["predictions"]) == 1
    p = j["predictions"][0]
    assert isinstance(p, float) and p > 0 and p == round(p, 1)

def test_batch_order_preserved(client):
    rows = [{**GOOD, "distance_km": d} for d in (5, 120, 30, 60, 1)]
    batch = post(client, rows).json()["predictions"]
    single = [post(client, [row]).json()["predictions"][0] for row in rows]
    assert batch == single
    assert batch[1] > batch[3] > batch[2] > batch[0] > batch[4]

@pytest.mark.parametrize("bad", [
    {**GOOD, "distance_km": -3},
    {**GOOD, "hour": 24},
    {**GOOD, "traffic_index": "heavy"},
    {k: v for k, v in GOOD.items() if k != "weight_kg"},
    {**GOOD, "rain": 2},
    {**GOOD, "weight_kg": 0},
])
def test_invalid_input_returns_422(client, bad):
    r = post(client, [bad])
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "validation_failed" and j["request_id"] == r.headers["X-Request-ID"]
    assert j["details"] and {"field", "msg"} <= set(j["details"][0])
    assert j["details"][0]["field"].startswith("instances.0")

def test_wrong_top_level_key(client):
    r = client.post(URL, json={"rows": [GOOD]})
    assert r.status_code == 422 and r.json()["details"][0]["field"] == "instances"

def test_cross_field_rule_infeasible(client):
    r = post(client, [GOOD, {**GOOD, "distance_km": 151, "n_stops": 21}])
    assert r.status_code == 422
    d = r.json()["details"][0]
    assert d["field"] == "instances.1" and "infeasible" in d["msg"]

def test_cross_field_rule_boundary_is_feasible(client):
    assert post(client, [{**GOOD, "distance_km": 150, "n_stops": 21}]).status_code == 200
    assert post(client, [{**GOOD, "distance_km": 151, "n_stops": 20}]).status_code == 200

def test_batch_size_limits(client):
    assert post(client, []).status_code == 422
    assert post(client, [GOOD] * 501).status_code == 422
    r = post(client, [GOOD] * 500)
    assert r.status_code == 200 and len(r.json()["predictions"]) == 500

def test_request_id_echoed(client):
    r = post(client, [GOOD], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["request_id"] == "abc-123"

def test_request_id_generated(client):
    r = post(client, [GOOD])
    rid = r.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f-]{36}", rid) and r.json()["request_id"] == rid
    assert post(client, [GOOD]).headers["X-Request-ID"] != rid

def test_request_id_in_error(client):
    r = post(client, [{**GOOD, "hour": -1}], headers={"X-Request-ID": "err-42"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-42" and r.json()["request_id"] == "err-42"
    r = post(client, [{**GOOD, "hour": -1}])
    assert r.json()["request_id"] == r.headers["X-Request-ID"]

def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": eta_app.VERSION}

def counter(text, path, status):
    m = re.search(rf'eta_requests_total{{path="{re.escape(path)}",status="{status}"}} (\S+)', text)
    return float(m.group(1)) if m else 0.0

def observed(text):
    return float(re.search(r"eta_request_latency_seconds_count (\S+)", text).group(1))

def test_metrics_output(client):
    before = client.get("/metrics").text
    post(client, [GOOD]); post(client, [GOOD]); post(client, [{**GOOD, "hour": 99}])
    text = client.get("/metrics").text
    assert counter(text, URL, 200) - counter(before, URL, 200) == 2
    assert counter(text, URL, 422) - counter(before, URL, 422) == 1
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", text)) >= 5
    assert "eta_request_latency_seconds_sum" in text
    assert observed(text) - observed(before) == 3
    assert 'path="/metrics"' not in text

def test_generic_500_when_model_raises(client, monkeypatch):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail /opt/models/weights.bin")
    monkeypatch.setattr(eta_app, "model", Broken())
    r = post(client, [GOOD], headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.json()["request_id"] == "boom-1" and r.headers["X-Request-ID"] == "boom-1"
    assert counter(client.get("/metrics").text, URL, 500) >= 1
