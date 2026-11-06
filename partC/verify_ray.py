import os, sys, time, json, collections, requests, ray, pandas as pd
from ray import serve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eta_ray

APP, BASE = "eta", "http://127.0.0.1:8100"
URL = f"{BASE}/v1/models/eta:predict"
ROWS = pd.read_csv(os.path.join(eta_ray.ROOT, "data/eta_fresh.csv"))[eta_ray.FEATURES].head(200).to_dict(orient="records")
IDS = [f"cust-{i:05d}" for i in range(1000)]
sess = requests.Session()

def ask(cid, i=0, beta=False):
    r = sess.post(URL, json={"customer_id": cid, "instances": [ROWS[i % len(ROWS)]]},
                  headers={"X-Beta": "1"} if beta else {}, timeout=10)
    assert r.status_code == 200, (r.status_code, r.text)
    j = r.json()
    assert j["arm"] == j["model_version"], j
    return j

def route_all(ids, i0=0, beta=False):
    out = {cid: ask(cid, i0 + k, beta) for k, cid in enumerate(ids)}
    return {c: j["arm"] for c, j in out.items()}, {(j["arm"], j["served_by"]) for j in out.values()}

def deploy(weight):
    t = time.time()
    serve.run(eta_ray.build(weight=weight), route_prefix="/", name=APP)
    assert requests.get(f"{BASE}/healthz", timeout=5).json()["canary_weight"] == weight
    print(f"  deployed build(weight={weight}) in {time.time() - t:.1f}s")

def status():
    st = serve.status().applications[APP]
    return {n: {str(k).split(".")[-1]: v for k, v in d.replica_states.items()} for n, d in st.deployments.items()}

def section(title):
    print(f"\n=== {title}")

ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR", log_to_driver=False)
serve.start(http_options={"host": "127.0.0.1", "port": 8100}, logging_config={"log_level": "WARNING"})

section("setup")
print("  ray cluster resources:", {k: v for k, v in ray.cluster_resources().items() if k in ("CPU", "memory")})
budget = eta_ray.PROD_REPLICAS * eta_ray.MODEL_CPUS + eta_ray.CAND_AUTOSCALING["max_replicas"] * eta_ray.MODEL_CPUS + eta_ray.ROUTER_CPUS
print(f"  CPU budget at max scale: {eta_ray.PROD_REPLICAS} x {eta_ray.MODEL_CPUS} (prod) + "
      f"{eta_ray.CAND_AUTOSCALING['max_replicas']} x {eta_ray.MODEL_CPUS} (candidate) + {eta_ray.ROUTER_CPUS} (router) = {budget} CPU")
assert budget <= 2
print("  candidate autoscaling_config:", json.dumps(eta_ray.CAND_AUTOSCALING))
deploy(0.2)
print("  replicas:", status())

section("(a) share of 1000 distinct customers routed to the candidate, weight = 0.2")
arms, seen = route_all(IDS)
share = sum(a == "v2" for a in arms.values()) / len(IDS)
print(f"  v1: {sum(a == 'v1' for a in arms.values())}  v2: {sum(a == 'v2' for a in arms.values())}  -> share {share:.3f}"
      f"  (allowed 0.16 - 0.24; binomial sd at n=1000 is 0.013)")
print(f"  replicas that answered: v1 x {len({r for a, r in seen if a == 'v1'})}, v2 x {len({r for a, r in seen if a == 'v2'})}")
assert abs(share - 0.2) <= 0.04
print("  PASS")

section("(b) 200 customers ask again (different delivery rows this time)")
sample = IDS[::5]
again, _ = route_all(sample, i0=100)
changed = [c for c in sample if again[c] != arms[c]]
print(f"  {len(sample)} customers ({sum(arms[c] == 'v2' for c in sample)} on v2): {len(changed)} changed arm")
assert not changed
print("  PASS")

section("(c) delete the app, redeploy the identical app, ask the same 200 customers")
_, before = route_all(sample[:20])
serve.delete(APP); time.sleep(2)
print("  app deleted; applications now:", list(serve.status().applications))
deploy(0.2)
after_redeploy, after = route_all(sample)
changed = [c for c in sample if after_redeploy[c] != arms[c]]
print(f"  replica ids before: {sorted(r[:8] for _, r in before)}")
print(f"  replica ids after : {sorted({r[:8] for _, r in after})}  (new replicas, same routing)")
print(f"  {len(sample)} customers: {len(changed)} changed arm")
assert not changed and not ({r for _, r in before} & {r for _, r in after})
print("  PASS")

section("(d) raise the weight 0.2 -> 0.5 and route all 1000 customers again")
deploy(0.5)
arms5, _ = route_all(IDS)
back = [c for c in IDS if arms[c] == "v2" and arms5[c] == "v1"]
moved = [c for c in IDS if arms[c] == "v1" and arms5[c] == "v2"]
share5 = sum(a == "v2" for a in arms5.values()) / len(IDS)
print(f"  share on v2: {share:.3f} -> {share5:.3f};  v1 -> v2: {len(moved)} customers;  v2 -> v1: {len(back)} customers")
print("  transitions:", dict(collections.Counter(f"{arms[c]}->{arms5[c]}" for c in IDS)))
assert not back and abs(share5 - 0.5) <= 0.05
print("  PASS")

section("(e) header override X-Beta: 1 for 50 customers whose normal arm is v1")
on_v1 = [c for c in IDS if arms5[c] == "v1"][:50]
plain, _ = route_all(on_v1)
forced, _ = route_all(on_v1, beta=True)
print(f"  without header: {dict(collections.Counter(plain.values()))}   with X-Beta: 1: {dict(collections.Counter(forced.values()))}")
assert len(on_v1) == 50 and set(plain.values()) == {"v1"} and set(forced.values()) == {"v2"}
print("  PASS")

section("summary")
print("  replicas:", status())
print("  all five checks passed")
serve.shutdown(); ray.shutdown()
