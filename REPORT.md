# Module 4 Assignment 5: SwiftParcel ETA service

**Machine:** Intel Core i3-1115G4 @ 3.0 GHz (2 cores / 4 threads), 7.5 GiB RAM, Linux, Python 3.13.14
(fastapi 0.138, scikit-learn 1.9.0, mlflow 3.15.1, ray 2.58.0). The load generator ran on the same machine as the server.

**Models:** v1 Ridge (fresh-data MAE 11.95 min), v2 GradientBoosting (6.10 min). Run steps are in `README.md`.

## Part A: REST service

**A1** `partA/eta_app.py` loads the model once at import (`ETA_MODEL`). Ranges and the infeasible rule are pydantic validators.
A middleware sets `X-Request-ID` (echoed or a new UUID), records the counter and histogram (skipping `/metrics`) and turns any
unexpected error into a generic 500.

**A2** `partA/test_eta_app.py`: 18 cases covering every listed area. All pass.

**A3.1** v1 on 1 uvicorn worker, batch 1, 4 s per level (`partA/loadtest_results.json`; all runs in `partA/results/loadtest_all.json`).

| concurrency | rps | p50 ms | p95 ms | p99 ms | errors | N/X ms (Little) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 324.2 | 2.9 | 3.9 | 4.8 | 0 | 3.1 |
| 2 | 428.2 | 4.5 | 5.7 | 8.0 | 0 | 4.7 |
| 4 | 411.0 | 9.1 | 13.6 | 23.8 | 0 | 9.7 |
| 8 | 486.8 | 16.1 | 18.6 | 21.8 | 0 | 16.4 |
| 16 | 484.2 | 33.0 | 38.6 | 41.5 | 0 | 33.0 |
| *32 (extra)* | 478.5 | 66.5 | 75.5 | 82.0 | 0 | 66.9 |
| *48 (extra)* | 469.0 | 100.2 | 151.2 | 172.4 | 0 | 102.3 |

**A3.2** Throughput peaks at X ≈ 480 rps and the single-request latency is R₀ ≈ 2.9 ms. By Little's Law the knee is at
N\* = X·R₀ ≈ 1.4, so the service **saturates at about 2 concurrent clients (~480 rps)**. After that, latency follows N/X: extra
clients only queue. Since p95 ≈ 1.15·N/X, p95 ≤ 80 ms holds up to about 32 in flight (75.5 ms at 32, 151 ms at 48).
**Capacity under the SLO is about 475 rps.**

**A3.3** Batch 1: **2.92 ms/row**. Batch 100: **0.037 ms/row** (~79× cheaper). The cost is a fixed per-request overhead (HTTP,
JSON, validation, DataFrame, and a `predict` call that takes ~0.5 ms for 1 or 100 rows). Each extra row adds only ~7 µs.

**A3.4** Change: `--workers 2`, because one process is GIL-bound to one core.

| concurrency | 1 worker rps / p95 | 2 workers rps / p95 | speed-up |
|---:|---:|---:|---:|
| 4 | 411.0 / 13.6 | 619.8 / 9.6 | 1.51× |
| 16 | 484.2 / 38.6 | 710.0 / 34.8 | 1.47× |
| 32 | 478.5 / 75.5 | 726.8 / 56.5 | 1.52× |

**It did not double: about 1.5×.** Two load generators in parallel still reached only 709 rps, and both workers were at
90–100 % CPU. The limit is the 2 physical cores, which the two workers share with the load generator.

**A3.5** A few slow requests barely move the mean, but they are what users feel, and a call that fans out hits the slowest one.
p95/p99 describe what most users actually experience and show saturation first.

## Part B: MLflow

**B1** `EtaPyfunc` returns `eta_minutes` (1 decimal) and `model_version`. Each model is logged with a signature, an input example
and pinned `pip_requirements`, and registered as `eta-model` in a SQLite store.

| version | alias | model | train MAE |
|---:|---|---|---:|
| 1 | prod | v1 Ridge | 11.66 |
| 2 | candidate | v2 GradientBoosting | 4.99 |

**B2** `decide()` is pure. `min_rel_gain` and `max_slice_regression` are relative to prod, and boundaries are inclusive.
`promotion_gate()` uses `make_data(2000, seed=99)` and times 200 single-row predictions. `partB/test_gate.py` has 14 boundary-aware
cases, all passing. Output: `partB/gate_output.txt`.

| fresh data | MAE | MAE rush | MAE rain | p95 1-row |
|---|---:|---:|---:|---:|
| prod v1 | 11.96 | 19.68 | 11.62 | 1.5 ms |
| candidate v2 | 6.11 | 8.58 | 6.29 | 1.6 ms |

Default thresholds: gain 0.489 ≥ 0.03, p95 1.6 ≤ 10 ms, both slices improve → **promote = true**.
With `min_rel_gain=0.60`: gain 0.489 < 0.60 → **promote = false**.

**B3** The same 200 single-row requests went to prod (:5101) and candidate (:5102) (`partB/shadow_output.txt`).

| mean \|diff\| | diff > 10 min | p95 prod | p95 candidate | MAE vs truth prod / cand |
|---:|---:|---:|---:|---:|
| 9.48 min | 35.0 % | 5.1 ms | 4.9 ms | 11.42 / 6.11 |

I would promote v2: it passes every gate criterion, halves the error and is just as fast. But 35 % of customers would see an
ETA more than 10 minutes different, so it should go out through a canary, not a switch.
A running `mlflow models serve` resolves the alias **once at start-up** and keeps that model in memory; the alias is only a pointer
in the registry. (Tested: after moving `prod` to version 2, :5101 still answered v1.)
Two ways to pick up the new version without dropping requests: **(1)** a rolling or blue-green replacement: start new instances,
wait until they are ready, shift traffic, drain the old ones; **(2)** a hot swap in the server: poll the alias, load the new model
in the background and swap the reference atomically.

## Part C: Ray Serve sticky canary

**C1** `EtaModel` loads the bundle once per replica. Prod has 2 replicas; the candidate autoscales from 1 to 3. Every replica uses
0.25 CPU, so the maximum is 1.5 of 2 CPUs. The arm is v2 if `sha256(salt:customer_id)` mapped to [0, 1) is below `weight`.
`X-Beta: 1` forces v2.

**C2** `partC/verify_ray.py` → `partC/verify_output.txt`; all assertions pass.

| check | result |
|---|---|
| (a) share at weight 0.2 | 220 / 1000 = **0.220** |
| (b) second call, 200 customers | 0 changed arm |
| (c) after delete + redeploy | new replica ids, 0 changed arm |
| (d) weight 0.2 → 0.5 | share 0.548; **v2 → v1: 0** |
| (e) `X-Beta: 1`, 50 requests | 50 / 50 on v2 |

**C3.1** `hash()` of a string is randomly salted per process, so different replicas or a restart would put a customer in
different arms. sha256 gives the same value everywhere.

**C3.2** Product: a customer should not see the ETA jump between two values on refresh (35 % of answers differ by more than
10 min). Analysis: the customer is the experimental unit, so outcomes can be attributed to one arm without mixing, and the
actual delivery time can be joined back to the arm that predicted it.

**C3.3** `target_ongoing_requests=2` keeps queueing short without scaling on single spikes. `upscale_delay_s=3` reacts quickly,
because a slow canary hurts customers. `downscale_delay_s=30` prevents flapping. `max_replicas=3` fits the 2-CPU budget, and
`min_replicas=1` keeps the canary warm. Measured (`partC/autoscale_demo.py`): 1 → 3 replicas about 7 s into the load, back to 1
about 27 s after it stopped.

## Part D: Release gate

**D1** `partD/smoke_eta.py` runs 8 checks and exits 0 or 1: health, model version, response contract, three model-sanity checks
(longer distance, heavier traffic and more stops never give a shorter ETA), invalid input → 422, and p95 latency.
Runs: `partD/results/smoke_output.txt` (passes for the correct version; a wrong version exits 1).

Abort criteria for a 10 % canary of v2 (each compared with v1 over the same period):

| # | metric | abort if | window |
|---|---|---|---|
| 1 | 5xx error rate (v2 arm) | > 1 % or > 2× v1 | 5 min, ≥ 200 requests |
| 2 | p95 latency (v2 arm) | > 80 ms or > 1.5× v1 | 3 consecutive 1-min windows |
| 3 | MAE vs actual delivery time (overall, rush, rain) | worse than v1 (slices by > 5 %) | rolling 2 h, ≥ 100 deliveries |
| 4 | ETAs outside [5, 600] min, or failed smoke probes | > 0.5 %, or 2 failures in a row | 15 min, probe every 5 min |

## Not tested

- Load tests used a client on the same 2-core machine; not tested with a separate client.
- Prometheus multiprocess mode with `--workers 2` (each worker's `/metrics` is separate).
- `mlflow models serve` only with `--env-manager local`; no virtualenv rebuild or Docker image.
- The zero-downtime alias pick-up (B3) and the abort criteria (D) are described, not implemented.
- Ray only on a single local 2-CPU node. Only Python 3.13 was used (not 3.10).
- The graders' own test suites.

## Sources

Adapted from the Lecture 10 notebooks: `rest_app.py`, `load_test.py`, `mlflow_register.py` with the gate and shadow solutions,
and `ray_serve_app.py` with the autoscaling loop. The Prometheus metrics follow `Monitoring/prom_client.py`. Use of a coding agent
is disclosed in `AI_DISCLOSURE.md`.
