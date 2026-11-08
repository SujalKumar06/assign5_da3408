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

Run everything from the repository root.

## Part A

```bash
python -m pytest partA -q
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --port 8000
python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4
```

## Part B

```bash
python -m pytest partB -q
python partB/eta_mlflow.py register
python partB/eta_mlflow.py gate
python partB/eta_mlflow.py gate --min-rel-gain 0.60
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
python partB/eta_mlflow.py shadow
```

## Part C

```bash
python partC/verify_ray.py
python partC/autoscale_demo.py
CANARY_WEIGHT=0.1 python partC/eta_ray.py
```

## Part D

```bash
python partD/smoke_eta.py --url http://localhost:8000 --expect-version v1
python partD/smoke_eta.py --url http://localhost:8100 --expect-version v2 --beta
```
