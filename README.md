# RingBreaker

Real-time mule-account and money-laundering-ring detection on payment graphs.

**Status: milestones 1 to 4 done** (features, baselines, causal GNN, hybrid; a streaming service
with bit-exact parity against the offline pipeline; and ring mining with per-transaction
explanations and an investigator console). Multi-seed confidence intervals, drift experiments and
monitoring dashboards are next (see roadmap).

## Why
UPI-linked fraud reached about 28 lakh cases in 2025, and regulators (RBI MuleHunter.AI, NPCI)
are pushing banks toward ML detection of *mule accounts*: accounts that receive scam money and
pass it on within minutes. Single-transaction rules miss these because the signal is relational:
many unrelated payers in, almost everything out again, through chains, fan-outs and cycles.

## Results on IBM AMLworld HI-Small
5.08M transactions, 5,177 laundering. Strict temporal split 60/20/20, so the test set is the
last 20% of the timeline (1.0M transactions, 0.177% laundering). The alert threshold is chosen on
validation and applied unchanged to test. Single run, seed 7. Treat differences under ~0.02 F1 as noise.

| Model | PR-AUC | Minority F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| B0 rules engine | 0.006 | 0.018 | 0.009 | 0.167 |
| B1 LightGBM, velocity features | 0.493 | 0.488 | 0.756 | 0.360 |
| B2 LightGBM + graph features | 0.662 | 0.664 | 0.857 | 0.542 |
| M1 causal temporal GNN (alone) | 0.624 | 0.642 | 0.779 | 0.546 |
| M2a hybrid: B2 + GNN score + embedding PCs | 0.670 | 0.662 | 0.791 | 0.570 |
| M2b hybrid: B2 + raw GNN score | 0.652 | 0.653 | 0.816 | 0.544 |
| M2c hybrid: B2 + percentile-normalised GNN score | **0.676** | **0.674** | 0.780 | 0.594 |

**What the table says, honestly**
- Relational features are the big win: rules → B1 → B2 takes F1 from 0.02 to 0.49 to 0.66.
  The single strongest feature is the 1-hour **pass-through ratio** (money leaving relative to
  money that just arrived), i.e. the mule signature.
- The GNN alone (0.642) is competitive with graph-feature LightGBM (0.664), without hand-built features.
  For reference, the Multi-GNN paper reports minority F1 of 57.2% for its adapted GIN on this
  dataset. That is *not* a like-for-like comparison: the paper's setup lets test edges see
  neighbours from the whole graph including later transactions, and uses different splits. Ours
  only ever sees earlier transactions, so it could run live.
- **The hybrid does not clearly beat B2** (+0.010 F1, within noise). Stacking is not a free win here.
- Embedding PCs from different GNNs are not comparable across models, and raw scores shift
  between the weaker out-of-fold models and the final one. Percentile-normalising scores
  (M2c) was the fix that worked best, and both M2a and M2b are kept as ablations.

Reproduce: `ringbreaker baselines`, then `ringbreaker gnn --epochs 20`.

## Serving: real-time scorer
`ringbreaker serve-bench` replays transactions one request at a time through the streaming
feature engine and LightGBM (B2). On a laptop CPU, one Python process, state in memory,
**p50 0.11 ms, p95 0.25 ms, p99 0.54 ms, p99.9 1.5 ms, 6.4K transactions/s**. Caveats: no
network hop or Redis yet; one rare ~320 ms outlier in 100K requests (suspected Python GC pause,
not yet investigated).

**Training/serving parity is tested**, not assumed. `tests/test_online_parity.py` checks that all
47 numeric features from the streaming engine equal the offline pipeline exactly, and
`tests/test_scorer.py` checks that final real-time scores equal offline batch scores. That test
found two real skew bugs while I was building this: float32 rounding order, and float
prefix-sum drift. Window sums are now exact integers in hundredths on both sides.

## Streaming service
```
 payment switch ──► Redpanda (Kafka API) ──► worker ──► Redis (event-set state, one Lua call/txn)
   (replay CLI)        topic: txns             │  └─► LightGBM B2 ──► topics: scores, alerts
                                               └─► Prometheus metrics :9100
 client ──HTTP POST /score──► FastAPI (same store + model) ──► score + alert + features
```
`docker compose up -d --build` starts Redis, Redpanda, the topics, the API (`:8000`) and the
worker (`:9100/metrics`). `scripts/reset_stack.sh` empties it; `ringbreaker replay --raw ... --rate 2000`
feeds it. Everything below was measured on the 12-core laptop on first transactions of HI-Small
(`reports/streaming_bench_HI-Small.json`).

| What | Result |
|---|---|
| Parity: 100K real transactions through Kafka → worker → Redis → LightGBM vs offline batch scores | **identical, max abs diff 0.0** |
| Worker throughput, one process, unthrottled replay | **about 10K txn/s** (was 5.4K/s before collapsing ~15 Redis commands per txn into one Lua script) |
| Worker end-to-end latency (produce → score delivered) at 2,000 txn/s | mean 32.6 ms (measured before the Lua change, not re-measured) |
| `POST /score`, one uvicorn process, concurrency 1 | p50 1.4 ms, p95 2.1 ms, p99 3.0 ms, 667 req/s |
| `POST /score`, concurrency 32 | 633 req/s, p50 33 ms, p99 196 ms. This is queueing on one Python process, not slower work |

Design decisions worth defending:
- **State is a set of timestamped events, not running counters.** Every feature is "events with
  time strictly before t" (`ZRANGEBYSCORE ... (t`). So redelivering a Kafka message is harmless
  (same member, same score), same-minute events do not see each other (matching offline), and a
  late event still gets correct point-in-time features inside the 7-day retention.
- **One Lua script per transaction.** It reads the four account windows, first-seen and pair
  history, then writes the transaction's own events, atomically and in one round trip. Redis
  runs scripts one at a time, so a pipelined batch is applied in order.
- **At-least-once, not exactly-once.** The worker flushes outputs, then commits offsets about every
  second. A crash replays up to a second of input, and the idempotent store makes that safe.
- **Ordering:** each topic has one partition, because transaction k+1's features depend on k.
- **Shared code on both paths:** `derive_features` is the single function that turns window
  aggregates into model inputs for the in-memory engine, Redis worker and API.

## Ring mining and investigator console
A score says "this payment looks like laundering". An investigator needs the operation: who funded
it, how it was split, where it ended. `ringbreaker rings` groups suspicious transactions into
**rings**, describes their shape, explains each transaction, and writes case files that
`ringbreaker console` serves as a small web UI.

![console](docs/console.jpg)

How it works (`rings.py`, `explain.py`, `ring_run.py`, `console.py`):
- **Grouping:** two suspicious transactions are linked when they share an account and happen
  within `delta` hours of each other; a ring is a linked group with at least one alert and at least
  `min_edges` transactions. Plain connected components would fuse unrelated activity through any
  busy account; the time gap prevents that. Weak neighbours (below the alert threshold but above an
  edge threshold) are pulled in, because mule chains contain hops that look ordinary alone.
  Parameters are tuned on validation by edge-level F1 and applied unchanged to test.
- **Shape:** time-respecting cycle search (hard node budget per ring), longest time-ordered path,
  and fan-in / fan-out degree give `cycle`, `scatter-gather`, `fan-in`, `fan-out`, `chain` or `small`. These are rules, not a learned classifier.
- **Explanations:** LightGBM's exact TreeSHAP on the B2 model; the top positive contributions per
  transaction are turned into sentences ("Sender has moved out 7,669x what it received in the last hour").
- **Console:** ring queue sorted by risk, force-laid money-flow graph (edge width = amount, colour =
  score), time-ordered transactions with reasons. Ground-truth labels are shown because this is research data.

Results on the **test** split (`reports/rings_*.json`):

| Dataset | Alerts | Rings to review | Edge F1: alerts → ring-flagged | Precision | Recall | Rings that are mostly laundering |
|---|---:|---:|---:|---:|---:|---:|
| IBM AMLworld HI-Small | 1,137 | 151 | 0.664 → **0.717** | 0.857 → 0.902 | 0.542 → 0.596 | 90% |
| Simulator, 600 operations | 1,183 | 59 | 0.986 → 0.992 | 0.993 → 0.995 | 0.979 → 0.989 | 100% |

On the simulator, where operations are known exactly (104 test operations), shape detection is
right for all 17 chains and all 13 cycles, 13/15 scatter-gathers (the other 2 read as fan-in), and
scam collections come out as `fan-in` in 10/14 rings.

**Read these numbers carefully**
- **On HI-Small, the gain is uncertain.** On *validation* the same rule moved F1 only 0.599 → 0.605;
  on test it moved 0.664 → 0.717. One run, one split, no confidence interval, so I would claim
  "no worse and 7x fewer items to review", not "+5 F1". Part of the gain comes from dropping lone
  alerts, which are mostly false positives, and part from pulling in linked low-score hops.
- **Most laundering transactions in HI-Small are not in a visible multi-transaction ring.** Linking
  the true laundering labels the same way (checked on validation), 72% of "operations" are a single transaction. That caps
  what ring mining can show there, and it also means rings *lose* some recall on lone laundering
  transactions (operation-level coverage at 50%: 0.37 alerts vs 0.32 rings). The raw AMLworld patterns file would
  give exact operations; I have not used it, so operations on HI-Small are a proxy.
- **The simulator is easy** (B2 already reaches F1 0.986), so its ring numbers show the pipeline
  works, not that real mule rings are this separable.
- **Shared accounts merge operations.** The simulator's shared exchange sink fused several
  operations into one 740-transaction ring; cycle search is skipped above 400 transactions.
- **TreeSHAP explains the model, not the world.** A reason says what pushed the score up, not that it is causal.

## How it works
| Piece | File |
|---|---|
| AMLworld CSV loader, currency normalisation, temporal split | `src/ringbreaker/data.py` |
| UPI-style simulator with labelled mule operations, merchant/payroll look-alikes, recruited mules | `simulate.py` |
| Point-in-time features: 1h/24h/7d velocity, distinct counterparties, pass-through, pair history, reverse edges, account age. O(n) memory via exact prefix sums and as-of joins | `features.py` |
| Online feature engine: same features from per-account incremental state | `online.py` |
| Rules (B0), LightGBM (B1/B2), imbalance-aware metrics | `rules.py`, `baselines.py`, `evaluate.py` |
| Causal temporal GNN: 2-hop, last-K earlier neighbours per direction, separate weights for in/out edges, mean/max/count aggregation | `gnn.py` |
| Stacking with out-of-fold GNN outputs (no label leakage), resumable stages | `gnn_run.py` |
| Real-time scorer and latency benchmark (in-memory) | `scorer.py` |
| Redis feature store (Lua), model bundle | `store.py`, `model.py` |
| Kafka scoring worker, API, replay tool | `worker.py`, `service.py`, `replay.py` |
| Compose stack, Dockerfile, reset + load-test scripts | `docker-compose.yml`, `Dockerfile`, `scripts/` |
| Ring mining (temporal edge components, cycle search), shapes, evaluation | `rings.py`, `ring_run.py` |
| TreeSHAP reasons, investigator console | `explain.py`, `console.py`, `static/console.html` |

Design choices worth defending:
- **Why a causal GNN, not the paper's transductive one:** a live system cannot see future transactions.
- **Why out-of-fold GNN outputs for stacking:** a GNN scored on its own training edges would make LightGBM over-trust it.
- **Why exact integer cents for sums:** float prefix sums lose precision as totals grow, and online running totals drift differently, so floats can never match across the two paths.
- **Why PR-AUC and F1, not accuracy or ROC-AUC:** at a 0.18% base rate, ROC-AUC is ~0.98 even for weak models (B1 has 0.983 and an F1 of 0.49).

## Quickstart
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev]" torch
.venv/bin/pytest -q                                   # core tests; the Redis/API tests need REDIS_URL (default redis://127.0.0.1:6390/0) and skip otherwise
# get HI-Small_Trans.csv (Kaggle: "IBM Transactions for Anti Money Laundering (AML)") into data/raw/
.venv/bin/ringbreaker baselines --raw data/raw/HI-Small_Trans.csv
.venv/bin/ringbreaker gnn --raw data/raw/HI-Small_Trans.csv --epochs 20
.venv/bin/ringbreaker serve-bench --raw data/raw/HI-Small_Trans.csv
# streaming stack
docker compose up -d --build
.venv/bin/ringbreaker replay --raw data/raw/HI-Small_Trans.csv --limit 100000 --rate 2000
curl -s localhost:9100/metrics | grep rb_worker_txns_total
.venv/bin/python scripts/load_test_api.py --raw data/raw/HI-Small_Trans.csv --n 20000 --concurrency 32
# rings + console (uses the features cached by `baselines`)
.venv/bin/ringbreaker rings --features data/processed/HI-Small_Trans.features.parquet --dataset HI-Small
.venv/bin/ringbreaker console --cases reports/rings/HI-Small.cases.json   # http://127.0.0.1:8001
# or without the real data:
.venv/bin/ringbreaker simulate --out data/raw/sim_upi.csv
```
Runs on a 14 GB laptop: baselines about 3 min, GNN + hybrid about 30 min on an RTX 3050 (6 GB).

## Known limitations
- Single seed per model, so no confidence intervals yet (this matters most for the ring-mining gain). Adding multi-seed runs is next.
- The console is read-only over a precomputed case file: no live feed from the stream, no case management or analyst feedback loop.
- Simulator laundering amounts are easier to separate than real data; use it for pipeline tests
  and drift experiments, not headline numbers.
- The `serve-bench` numbers are in-process (no network or Redis); the streaming numbers above are the realistic ones.
- Streaming runs one ordered partition and one worker (about 10K txn/s). Going further needs account-sharded state with a two-phase lookup, because every transaction touches two accounts. Redis holds 7 days of events per account in memory.
- Only the LightGBM model is served online. The GNN needs neighbour sampling at request time and is not wired into the stream yet.
- Redpanda here is the single-node dev container; the compose file is a demo, not a production deployment (no auth, replication or persistence tuning).
- Latency was measured at 2,000 txn/s once, before the Lua rewrite; the p95/p99 tail of the worker path is not characterised yet.
- The API handles concurrent requests in arrival order, so concurrent scoring is not strictly stream-ordered; use the Kafka path when exact point-in-time parity matters.
- Only HI-Small so far; LI-Small and the Medium/Large sets are not run.

## Roadmap
1. ✅ Loader, simulator, point-in-time features, B0/B1/B2
2. ✅ Causal temporal GNN, out-of-fold stacking, hybrid
3. ✅ Real-time scoring: online engine + parity tests, Redpanda stream, Redis state, FastAPI service, Docker Compose, Prometheus metrics
4. ✅ Ring mining (temporal edge components + cycle search), TreeSHAP explanations, investigator console
5. ⬜ Multi-seed confidence intervals, LI-Small, realistic simulator, drift experiments, monitoring (Prometheus/Grafana)
6. ⬜ Demo, write-up
