import os, time, hashlib, joblib, pandas as pd
from typing import List, Dict, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from ray import serve
from ray.serve.handle import DeploymentHandle

FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALT = "eta-canary-v2"

# CPU budget at max scale: 2 x 0.25 + 3 x 0.25 + 0.25 = 1.5 of 2 CPUs
MODEL_CPUS, ROUTER_CPUS = 0.25, 0.25
PROD_REPLICAS = 2
CAND_AUTOSCALING = dict(min_replicas=1, max_replicas=3, initial_replicas=1,
                        target_ongoing_requests=2,
                        upscale_delay_s=3, downscale_delay_s=30,
                        metrics_interval_s=1, look_back_period_s=5)

def bucket(customer_id: str) -> float:
    h = hashlib.sha256(f"{SALT}:{customer_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64

def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    # monotone in weight: raising it only moves customers v1 -> v2
    return "v2" if beta or bucket(customer_id) < weight else "v1"

@serve.deployment(
    ray_actor_options={"num_cpus": MODEL_CPUS},
    max_ongoing_requests=16,
    health_check_period_s=5,
    logging_config={"log_level": "WARNING"})
class EtaModel:
    def __init__(self, path: str, extra_work_ms: float = 0.0):
        self.extra = extra_work_ms / 1000.0
        b = joblib.load(path)
        self.model, self.cols, self.version = b["model"], b["feature_columns"], b["version"]
        self.replica = serve.get_replica_context().replica_id.unique_id
    async def __call__(self, rows: List[Dict]):
        X = pd.DataFrame(rows)[self.cols]
        minutes = self.model.predict(X)
        if self.extra: time.sleep(self.extra)
        return {"predictions": [round(float(m), 1) for m in minutes], "model_version": self.version,
                "served_by": self.replica}
    async def check_health(self):
        if self.model is None: raise RuntimeError("model missing")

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

class Req(BaseModel):
    customer_id: str = Field(min_length=1, max_length=200)
    instances: List[Delivery] = Field(min_length=1, max_length=500)

api = FastAPI(title="SwiftParcel ETA (Ray Serve, sticky canary)")

@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": ROUTER_CPUS}, logging_config={"log_level": "WARNING"})
@serve.ingress(api)
class Router:
    def __init__(self, prod: DeploymentHandle, cand: DeploymentHandle, weight: float):
        self.h = {"v1": prod, "v2": cand}
        self.w = weight
    @api.get("/healthz")
    def healthz(self): return {"status": "ok", "canary_weight": self.w}
    @api.post("/v1/models/eta:predict")
    async def predict(self, req: Req, x_beta: Optional[str] = Header(default=None)):
        arm = choose_arm(req.customer_id, self.w, beta=(x_beta == "1"))
        try:
            out = await self.h[arm].remote([d.model_dump() for d in req.instances])
        except Exception:
            raise HTTPException(500, f"{arm} inference failed")
        return {**out, "arm": arm}

def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    prod = EtaModel.options(name="EtaModelV1", num_replicas=PROD_REPLICAS).bind(
        os.path.join(ROOT, "data/eta_v1.joblib"), extra_work_ms)
    cand = EtaModel.options(name="EtaModelV2", autoscaling_config=CAND_AUTOSCALING).bind(
        os.path.join(ROOT, "data/eta_v2.joblib"), extra_work_ms)
    return Router.bind(prod, cand, weight)

if __name__ == "__main__":
    import ray
    ray.init(num_cpus=int(os.getenv("RAY_CPUS", "2")), include_dashboard=False, ignore_reinit_error=True)
    serve.start(http_options={"host": "0.0.0.0", "port": 8100})
    serve.run(build(float(os.getenv("CANARY_WEIGHT", "0.1"))), route_prefix="/", name="eta")
    print("Serve is up on :8100")
    while True: time.sleep(3600)
