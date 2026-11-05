import os, sys, json, time, argparse, joblib, sklearn, mlflow, mlflow.pyfunc, pandas as pd, numpy as np
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
def tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
NAME = "eta-model"
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
PIP = [f"scikit-learn=={sklearn.__version__}", f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
       f"joblib=={joblib.__version__}"]

class EtaPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.m, self.cols, self.ver = b["model"], b["feature_columns"], b["version"]
    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.cols]
        return pd.DataFrame({"eta_minutes": self.m.predict(X).round(1), "model_version": self.ver})

def registry_table(client=None):
    client = client or MlflowClient()
    aliases = client.get_registered_model(NAME).aliases
    rows = []
    for v in sorted(client.search_model_versions(f"name='{NAME}'"), key=lambda v: int(v.version)):
        run = client.get_run(v.run_id)
        rows.append(dict(version=int(v.version), aliases=",".join(a for a, n in aliases.items() if str(n) == str(v.version)),
                         bundle=run.data.params.get("bundle_version"), algorithm=run.data.params.get("algorithm"),
                         train_mae=round(run.data.metrics.get("train_mae", float("nan")), 2), run_id=v.run_id[:8]))
    return pd.DataFrame(rows)

def register():
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("eta-serving")
    client = MlflowClient()
    train = pd.read_csv("data/eta_train.csv")
    Xs = train[FEATURES].astype("float64")
    out_example = pd.DataFrame({"eta_minutes": [42.5], "model_version": ["v1"]})
    sig = infer_signature(Xs.head(5), out_example)
    versions = {}
    for ver in ("v1", "v2"):
        bundle = f"data/eta_{ver}.joblib"
        b = joblib.load(bundle)
        mae = mean_absolute_error(train.eta_minutes, b["model"].predict(train[b["feature_columns"]]))
        algo = type(b["model"]).__name__ if ver == "v2" else "Ridge (StandardScaler pipeline)"
        with mlflow.start_run(run_name=f"eta-{ver}"):
            mlflow.log_params({"algorithm": algo, "bundle_version": ver, "features": ",".join(FEATURES)})
            mlflow.log_metric("train_mae", mae)
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(), artifacts={"bundle": bundle},
                signature=sig, input_example=Xs.head(2), pip_requirements=PIP,
                code_paths=[os.path.abspath(__file__)],  # ship this module so EtaPyfunc can be unpickled anywhere
                registered_model_name=NAME)
        versions[ver] = info.registered_model_version
        print(ver, "train MAE", round(mae, 2), "->", info.model_uri, "registered as version", versions[ver])
    client.set_registered_model_alias(NAME, "prod", versions["v1"])
    client.set_registered_model_alias(NAME, "candidate", versions["v2"])
    for a in ("prod", "candidate"):
        print(a, "-> version", client.get_model_version_by_alias(NAME, a).version)
    return registry_table(client)

def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    eps = 1e-9  # exact boundaries survive float rounding
    gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    criteria = {
        "mae_gain": {"prod": prod["mae"], "cand": cand["mae"], "rel_gain": round(gain, 4),
                     "min": min_rel_gain, "pass": bool(gain >= min_rel_gain - eps)},
        "p95_latency": {"cand_ms": cand["p95_ms"], "max": max_p95_ms, "pass": bool(cand["p95_ms"] <= max_p95_ms + eps)},
    }
    for s in ("rush", "rain"):
        p, c = prod[f"mae_{s}"], cand[f"mae_{s}"]
        reg = (c - p) / p
        criteria[f"slice_{s}"] = {"prod": p, "cand": c, "rel_regression": round(reg, 4),
                                  "max": max_slice_regression, "pass": bool(reg <= max_slice_regression + eps)}
    return {"criteria": criteria, "promote": all(v["pass"] for v in criteria.values())}

def _fresh():
    try:
        import eta_data
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import eta_data
    return eta_data.make_data(2000, seed=99)

def evaluate(alias, fresh, n_latency=200):
    m = mlflow.pyfunc.load_model(f"models:/{NAME}@{alias}")
    X, y = fresh[FEATURES].astype("float64"), fresh.eta_minutes.to_numpy()
    out = m.predict(X)
    err = np.abs(out.eta_minutes.to_numpy() - y)
    rush, rain = fresh.hour.isin(RUSH_HOURS).to_numpy(), (fresh.rain == 1).to_numpy()
    for i in range(20): m.predict(X.iloc[[i]])
    lat = []
    for i in range(n_latency):
        t = time.perf_counter(); m.predict(X.iloc[[i]]); lat.append((time.perf_counter() - t) * 1000)
    return dict(version=str(out.model_version.iloc[0]), mae=round(float(err.mean()), 3),
                mae_rush=round(float(err[rush].mean()), 3), mae_rain=round(float(err[rain].mean()), 3),
                p95_ms=round(float(np.percentile(lat, 95)), 3), n=len(y), n_rush=int(rush.sum()), n_rain=int(rain.sum()))

def promotion_gate(**thresholds):
    mlflow.set_tracking_uri(tracking_uri())
    fresh = _fresh()
    prod, cand = evaluate("prod", fresh), evaluate("candidate", fresh)
    return {**decide(prod, cand, **thresholds), "metrics": {"prod": prod, "candidate": cand}, "thresholds": thresholds}

def shadow(prod_url="http://localhost:5101/invocations", cand_url="http://localhost:5102/invocations", n=200):
    import requests
    fresh = pd.read_csv("data/eta_fresh.csv").head(n)
    sess = requests.Session()
    urls = {"prod": prod_url, "candidate": cand_url}
    lat, eta, ver = {k: [] for k in urls}, {k: [] for k in urls}, {k: set() for k in urls}
    for i, rec in enumerate(fresh[FEATURES].to_dict(orient="records")):
        order = list(urls) if i % 2 == 0 else list(urls)[::-1]
        for k in order:
            t = time.perf_counter()
            r = sess.post(urls[k], json={"dataframe_records": [rec]}, timeout=10)
            lat[k].append((time.perf_counter() - t) * 1000)
            r.raise_for_status()
            p = r.json()["predictions"][0]
            eta[k].append(p["eta_minutes"]); ver[k].add(p["model_version"])
    a, b, y = np.array(eta["prod"]), np.array(eta["candidate"]), fresh.eta_minutes.to_numpy()
    diff = np.abs(a - b)
    return {"requests_per_server": n, "versions": {k: sorted(v) for k, v in ver.items()},
            "mean_abs_diff_min": round(float(diff.mean()), 2),
            "pct_diff_gt_10min": round(float((diff > 10).mean() * 100), 1),
            "max_abs_diff_min": round(float(diff.max()), 1),
            "p95_ms": {k: round(float(np.percentile(lat[k], 95)), 1) for k in urls},
            "p50_ms": {k: round(float(np.percentile(lat[k], 50)), 1) for k in urls},
            "mae_vs_truth_min": {"prod": round(float(np.abs(a - y).mean()), 2), "candidate": round(float(np.abs(b - y).mean()), 2)}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "table", "gate", "shadow"])
    ap.add_argument("--min-rel-gain", type=float); ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float); ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    mlflow.set_tracking_uri(tracking_uri())
    if a.cmd == "register":
        print(register().to_string(index=False))
    elif a.cmd == "table":
        print(registry_table().to_string(index=False))
    elif a.cmd == "gate":
        th = {k: v for k, v in dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                                    max_slice_regression=a.max_slice_regression).items() if v is not None}
        print(f"promotion_gate({', '.join(f'{k}={v}' for k, v in th.items()) or 'default thresholds'})")
        print(json.dumps(promotion_gate(**th), indent=2))
    else:
        print(json.dumps(shadow(n=a.n), indent=2))
