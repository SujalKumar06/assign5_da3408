import os, time, uuid, joblib
import pandas as pd
from typing import List
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, model_validator
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from prometheus_client import disable_created_metrics

MODEL_PATH = os.getenv("ETA_MODEL", "data/eta_v1.joblib")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", MODEL_PATH)
bundle = joblib.load(MODEL_PATH)  # loaded once at startup, never per request
model, FEATURES, VERSION = bundle["model"], bundle["feature_columns"], bundle["version"]

class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self

class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=500)

disable_created_metrics()
REGISTRY = CollectorRegistry()
requests_total = Counter("eta_requests", "HTTP requests by path and status code", ["path", "status"],
                         registry=REGISTRY)
latency = Histogram("eta_request_latency_seconds", "end-to-end request latency (seconds)", registry=REGISTRY,
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1, 2.5))
KNOWN_PATHS = {"/v1/models/eta:predict", "/healthz"}

app = FastAPI(title="SwiftParcel ETA service")

@app.middleware("http")
async def observe(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        resp = JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    resp.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":
        path = request.url.path if request.url.path in KNOWN_PATHS else "other"
        requests_total.labels(path=path, status=str(resp.status_code)).inc()
        latency.observe(time.perf_counter() - t0)
    return resp

@app.exception_handler(RequestValidationError)
async def validation_failed(request: Request, exc: RequestValidationError):
    details = [{"field": "body" if e["type"] == "json_invalid" else ".".join(str(p) for p in e["loc"] if p != "body") or "body",
                "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_failed", "details": details,
                                                  "request_id": request.state.request_id})

@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": VERSION}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    # plain def: runs in a thread pool, so sklearn does not block the event loop
    rid = request.state.request_id
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURES]
        minutes = model.predict(X)
    except Exception:
        return JSONResponse(status_code=500, content={"error": "inference_failed", "request_id": rid})
    return {"predictions": [round(float(m), 1) for m in minutes], "model_version": VERSION, "request_id": rid}
