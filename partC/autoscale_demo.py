import os, sys, time, threading, requests, ray, pandas as pd
from ray import serve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eta_ray

URL = "http://127.0.0.1:8100/v1/models/eta:predict"
ROW = pd.read_csv(os.path.join(eta_ray.ROOT, "data/eta_fresh.csv"))[eta_ray.FEATURES].head(1).to_dict(orient="records")

ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR", log_to_driver=False)
serve.start(http_options={"host": "127.0.0.1", "port": 8100}, logging_config={"log_level": "WARNING"})
serve.run(eta_ray.build(weight=1.0, extra_work_ms=50), route_prefix="/", name="eta")
print("autoscaling_config:", eta_ray.CAND_AUTOSCALING)

def n_replicas():
    d = serve.status().applications["eta"].deployments["EtaModelV2"]
    return d.replica_states.get("RUNNING", 0) if isinstance(d.replica_states, dict) else 0

load_on, done, stats = True, False, {"ok": 0, "err": 0}
def client():
    s = requests.Session()
    while load_on:
        r = s.post(URL, json={"customer_id": "load", "instances": ROW}, timeout=10)
        stats["ok" if r.status_code == 200 else "err"] += 1

timeline, t0 = [], time.time()
def poll():
    while not done:
        timeline.append((round(time.time() - t0), n_replicas(), stats["ok"])); time.sleep(1)
threading.Thread(target=poll).start()
clients = [threading.Thread(target=client) for _ in range(8)]
for c in clients: c.start()
time.sleep(20); load_on = False
for c in clients: c.join()
t_idle = round(time.time() - t0)
time.sleep(40); done = True; time.sleep(1.5)

print(f"load: 8 clients for 20 s -> {stats['ok']} OK, {stats['err']} errors; idle from t={t_idle}s")
print(" t_s  v2_replicas  rps_last_s")
prev = 0
for t, n, ok in timeline:
    print(f"{t:4d}  {n:11d}  {ok - prev:10d}"); prev = ok
up = [t for t, n, _ in timeline if n == timeline[0][1] + 1 or n > timeline[0][1]]
print("max replicas:", max(n for _, n, _ in timeline), "| first scale-up at t =", up[0] if up else None,
      "s | final replicas:", timeline[-1][1])
serve.shutdown(); ray.shutdown()
