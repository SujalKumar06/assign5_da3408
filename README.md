# AI Operations (AIOps): Module 4 assignment (SwiftParcel ETA service)

```
REPORT.md          tables, answers, machine, not tested
partA/             eta_app.py  test_eta_app.py  loadtest_results.json  results/
partB/             eta_mlflow.py  test_gate.py  gate_output.txt  shadow_output.txt  results/
partC/             eta_ray.py  verify_ray.py  verify_output.txt  autoscale_demo.py  results/
partD/             smoke_eta.py  results/
```

## Setup

```bash
conda create -n aiops python=3.13 -y && conda activate aiops
pip install -r requirements.txt
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
```

Run everything from the repository root. Servers keep running, so they get their own terminal. In every new terminal run
`conda activate aiops` and `cd` to the repository root first. Stop a server with `Ctrl+C` before starting the next one on the same port.

## Part A

Terminal 1:

```bash
python -m pytest partA -q
```

Terminal 2 (server):

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --port 8000
```

Terminal 1:

```bash
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 1
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100
```

Terminal 2: `Ctrl+C`, then restart with 2 workers:

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --port 8000 --workers 2
```

Terminal 1:

```bash
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 32 --duration 4
```

Terminal 2: `Ctrl+C`.

## Part B

Terminal 1:

```bash
python -m pytest partB -q
python partB/eta_mlflow.py register
python partB/eta_mlflow.py gate
python partB/eta_mlflow.py gate --min-rel-gain 0.60
```

Terminal 2 (server, prod):

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
```

Terminal 3 (server, candidate):

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
```

Terminal 1:

```bash
python partB/eta_mlflow.py shadow
```

Terminals 2 and 3: `Ctrl+C`.

## Part C

Terminal 1 (each script starts and stops its own Ray):

```bash
python partC/verify_ray.py
python partC/autoscale_demo.py
```

## Part D

Terminal 2 (server, Part A):

```bash
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --port 8000
```

Terminal 1:

```bash
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v2
```

The second run expects the wrong version, so it fails with exit code 1.

Optional, against Ray. Terminal 2: `Ctrl+C`, then:

```bash
CANARY_WEIGHT=0.1 python partC/eta_ray.py
```

Terminal 1, once it prints `Serve is up on :8100`:

```bash
python partD/smoke_eta.py --url http://localhost:8100 --expect-version v2 --beta
```

Terminal 2: `Ctrl+C`.
