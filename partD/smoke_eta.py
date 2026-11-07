import argparse, math, sys, time, requests, numpy as np

BASE_ROW = {"distance_km": 25.0, "n_stops": 6, "hour": 13, "weekday": 2, "traffic_index": 0.5, "rain": 0, "weight_kg": 10.0}

class Smoke:
    def __init__(self, url, customer_id, beta):
        url = url.rstrip("/").removesuffix("/v1/models/eta:predict")
        self.url, self.cid = url, customer_id
        self.sess = requests.Session()
        self.headers = {"X-Beta": "1"} if beta else {}
        self.results = []
    def predict(self, rows):
        # customer_id is ignored by Part A and needed by the Part C router
        return self.sess.post(f"{self.url}/v1/models/eta:predict", json={"customer_id": self.cid, "instances": rows},
                              headers=self.headers, timeout=10)
    def etas(self, rows):
        r = self.predict(rows); r.raise_for_status()
        return r.json()["predictions"]
    def check(self, name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:24s} {detail}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="server base URL, e.g. http://localhost:8000")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--n-latency", type=int, default=50, help="single-row requests used for the p95 check")
    ap.add_argument("--customer-id", default="smoke-test")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (forces the candidate on the Ray router)")
    a = ap.parse_args()
    s = Smoke(a.url, a.customer_id, a.beta)
    print(f"smoke test {s.url}  expect-version={a.expect_version}  max-p95-ms={a.max_p95_ms}")

    def health():
        r = s.sess.get(f"{s.url}/healthz", timeout=5)
        return r.status_code == 200 and r.json().get("status") == "ok", f"HTTP {r.status_code} {r.text[:80]}"

    def version():
        r = s.predict([BASE_ROW]); j = r.json()
        return r.status_code == 200 and j.get("model_version") == a.expect_version, \
            f"HTTP {r.status_code}, model_version={j.get('model_version')!r}"

    def contract():
        rows = [{**BASE_ROW, "distance_km": d, "hour": h} for d, h in [(3, 2), (60, 8), (15, 17), (110, 11), (8, 22)]]
        batch = s.etas(rows)
        single = [s.etas([r])[0] for r in rows]
        ok = (len(batch) == len(rows) and batch == single
              and all(isinstance(p, (int, float)) and math.isfinite(p) and 0 < p < 24 * 60 and p == round(p, 1) for p in batch))
        return ok, f"batch of 5 -> {batch} (same order as single calls: {batch == single})"

    def monotone(field, values, label):
        def fn():
            p = s.etas([{**BASE_ROW, field: v} for v in values])
            return all(b >= a for a, b in zip(p, p[1:])), f"{label} {values} -> ETA {p}"
        return fn

    def invalid():
        bad = {**BASE_ROW, "hour": 25}
        infeasible = {**BASE_ROW, "distance_km": 200, "n_stops": 30}
        r1, r2 = s.predict([bad]), s.predict([infeasible])
        ok = r1.status_code == 422 and r2.status_code == 422 and "infeasible" in r2.text
        return ok, f"hour=25 -> HTTP {r1.status_code}; 200 km + 30 stops -> HTTP {r2.status_code}"

    def latency():
        for _ in range(5): s.predict([BASE_ROW])
        lat = []
        for i in range(a.n_latency):
            t = time.perf_counter(); r = s.predict([{**BASE_ROW, "distance_km": 5 + i}]); r.raise_for_status()
            lat.append((time.perf_counter() - t) * 1000)
        p95 = float(np.percentile(lat, 95))
        return p95 <= a.max_p95_ms, f"p95 {p95:.1f} ms over {a.n_latency} single-row requests (max {a.max_p95_ms})"

    s.check("health", health)
    s.check("model version", version)
    s.check("response contract", contract)
    s.check("sanity: distance", monotone("distance_km", [2, 10, 40, 120], "longer distance never faster:"))
    s.check("sanity: traffic", monotone("traffic_index", [0.0, 0.3, 0.6, 0.9], "heavier traffic never faster:"))
    s.check("sanity: stops", monotone("n_stops", [1, 5, 15, 30], "more stops never faster:"))
    s.check("invalid input -> 422", invalid)
    s.check("latency p95", latency)
    n_ok = sum(s.results)
    print(f"{n_ok}/{len(s.results)} checks passed -> {'RELEASE OK' if n_ok == len(s.results) else 'BLOCK RELEASE'}")
    return 0 if n_ok == len(s.results) else 1

if __name__ == "__main__":
    sys.exit(main())
