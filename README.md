# RingBreaker

**Real-time mule-account and money-laundering-ring detection on streaming payment graphs.**
From raw transactions to an investigator's case file: point-in-time features, a causal temporal
GNN, a Kafka → Redis → LightGBM scoring service with proven training/serving parity, ring mining
with cycle search, TreeSHAP reasons, and a web console.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)
![tests](https://github.com/Kushagra514/ringbreaker/actions/workflows/ci.yml/badge.svg)

![Investigator console showing a 77-transaction cycle ring on IBM AMLworld HI-Small](docs/console.jpg)

## Why this problem
UPI-linked fraud reached about 28 lakh cases in 2025, and regulators (RBI MuleHunter.AI, NPCI) are
pushing banks toward ML detection of *mule accounts*: accounts that receive scam money and pass it
on within minutes. A single-transaction rule cannot see this. The signal is relational: many
unrelated payers in, almost everything out again, through chains, fan-outs and cycles. And the
decision has to be made in tens of milliseconds, on a stream, using only what has already happened.

## Results at a glance
All on the strict **temporal** test split (last 20% of the timeline) of IBM AMLworld **HI-Small**:
5.08M transactions, 0.177% laundering. Alert thresholds are chosen on validation and applied
unchanged to test. Single seed unless stated; differences under ~0.02 F1 should be treated as noise.

| Question | Answer |
|---|---|
| How much do relational features matter? | Rules → velocity features → graph features: minority F1 **0.02 → 0.49 → 0.66** |
| Does a GNN beat hand-built graph features? | Not alone (0.64 vs 0.66), but it needs no feature engineering, and it is *causal*: it only sees earlier transactions, so it could run live |
| Does stacking GNN + LightGBM help? | Barely (+0.010 F1, within noise). Reported as it is |
| Is the live service faithful to the offline model? | **Bit-exact**: 100,000 real transactions through Kafka → Redis → LightGBM score identically to offline batch (max abs diff 0.0) |
| How fast is it? | **~10K txn/s** per worker; `/score` p50 **1.4 ms**, p99 3.0 ms (single process) |
| Do rings help an investigator? | 1,137 alerts collapse into **151 rings** to review, and ring-flagged F1 goes 0.664 → 0.717 (uncertain, see below) |

<details open>
<summary><b>Model comparison (HI-Small test)</b></summary>

| Model | PR-AUC | Minority F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| B0 rules engine | 0.006 | 0.018 | 0.009 | 0.167 |
| B1 LightGBM, velocity features | 0.493 | 0.488 | 0.756 | 0.360 |
| B2 LightGBM + graph features | 0.662 | 0.664 | 0.857 | 0.542 |
| M1 causal temporal GNN (alone) | 0.624 | 0.642 | 0.779 | 0.546 |
| M2a hybrid: B2 + GNN score + embedding PCs | 0.670 | 0.662 | 0.791 | 0.570 |
| M2b hybrid: B2 + raw GNN score | 0.652 | 0.653 | 0.816 | 0.544 |
| M2c hybrid: B2 + percentile-normalised GNN score | **0.676** | **0.674** | 0.780 | 0.594 |

For reference, the Multi-GNN paper reports minority F1 57.2% for its adapted GIN on this dataset.
That is **not** a like-for-like comparison: the paper's setup lets test edges see neighbours from the
whole graph including later transactions, and uses different splits. Ours only ever sees the past.
</details>

## Architecture
```mermaid
flowchart LR
  subgraph offline [Offline: training and evaluation]
    CSV[AMLworld CSV or UPI simulator] --> FEAT[Point-in-time features<br/>prefix sums + as-of joins]
    FEAT --> LGB[LightGBM B1 / B2]
    CSV --> GNN[Causal temporal GNN]
    GNN -- out-of-fold scores --> HYB[Hybrid stacker]
    FEAT --> HYB
  end
  subgraph online [Online: streaming service]
    SW[Payment switch / replay] --> RP[(Redpanda<br/>txns)]
    RP --> W[Worker<br/>batched, at-least-once]
    W <--> R[(Redis<br/>event-set state<br/>1 Lua call per txn)]
    W --> M[LightGBM B2]
    M --> OUT[(scores / alerts topics)]
    C[Client] -- POST /score --> API[FastAPI] <--> R
    API --> M
  end
  subgraph invest [Investigation]
    SC[Scored transactions] --> RING[Ring mining<br/>temporal components + cycle search]
    RING --> SHAP[TreeSHAP reasons]
    SHAP --> CON[Investigator console]
  end
  LGB -. same model file .-> M
  LGB --> SC
```

## What is technically interesting here

**1. Point-in-time features on 5M rows in 4.7 GB.** Every feature (1h / 24h / 7d counts, sums,
distinct counterparties, pass-through ratio, pair history, reverse edges, account age) uses only
strictly earlier events. Rolling windows in polars ran out of memory, so features are computed with
prefix sums and as-of joins, in exact int64 cents, on a 14 GB laptop.

**2. Training/serving parity is a tested invariant, not a hope.** The online engine, the Redis
store and the offline pipeline must produce the same 47 numbers. The parity test found two real
skew bugs (float32 rounding order, and float prefix-sum drift versus running totals), both fixed by
using exact integer cents on both sides. The full stack is checked end to end: scores read back from
the Kafka `scores` topic equal offline batch scores on 100K real transactions.

**3. Redis state as a set of timestamped events, not counters.** Features are queries of the form
"events with time strictly before *t*" (`ZRANGEBYSCORE ... (t`). That makes the pipeline
**idempotent** (redelivered Kafka messages re-add the same member at the same score), keeps
same-minute events invisible to each other exactly as offline does, and gives late events correct
point-in-time features inside the 7-day retention. One Lua script per transaction does reads,
then writes, atomically in one round trip: it doubled worker throughput from 5.4K to ~10K txn/s.

**4. A causal temporal GNN instead of the paper's transductive one.** Last-K earlier neighbours per
direction, 2 hops, separate weights for incoming and outgoing edges (reverse message passing),
mean/max/log-count aggregation, a vectorised `searchsorted` sampler, trained on a single laptop GPU.
A unit test asserts the sampler never returns a non-earlier edge.

**5. Stacking without label leakage.** GNN outputs for the LightGBM training period come from
out-of-fold models. Embeddings from different GNNs live in different latent spaces and raw scores
shift between weaker OOF models and the final one, so the best variant (M2c) maps each score to a
percentile of its own reference distribution. Variants M2a/M2b are kept as ablations.

**6. Ring mining that respects time.** Suspicious transactions are linked when they share an
account within a time gap, which stops plain connected components from fusing unrelated activity
through any busy account. A bounded, time-respecting DFS finds cycles; rules label rings `cycle`,
`scatter-gather`, `fan-in`, `fan-out` or `chain`.

**7. Evaluation that does not flatter the model.** Strict temporal split, thresholds fixed on
validation, PR-AUC and minority-class F1 instead of accuracy or ROC-AUC (ROC-AUC is 0.983 for the
weak B1 model whose F1 is 0.49), and every caveat written down next to the number it qualifies.

## Streaming service
```bash
docker compose up -d --build          # Redis, Redpanda, topics, API :8000, worker :9100/metrics
ringbreaker replay --raw data/raw/HI-Small_Trans.csv --limit 100000 --rate 2000
curl -s localhost:9100/metrics | grep rb_worker_txns_total
python scripts/load_test_api.py --raw data/raw/HI-Small_Trans.csv --n 20000 --concurrency 32
```

| Measurement (12-core laptop, B2 model) | Result |
|---|---|
| Parity: 100K real txns through Kafka → worker → Redis → LightGBM vs offline | **identical** (max abs diff 0.0) |
| Worker throughput, one process, unthrottled replay | **~10K txn/s** (was 5.4K/s with ~15 Redis commands per txn) |
| Worker end-to-end latency at 2,000 txn/s | mean 32.6 ms (measured before the Lua rewrite, not repeated) |
| `POST /score`, concurrency 1 | p50 1.4 ms, p95 2.1 ms, p99 3.0 ms, 667 req/s |
| `POST /score`, concurrency 32 | 633 req/s, p50 33 ms: queueing on one Python process, not slower work |
| In-process scorer (`serve-bench`, no network or Redis) | p50 0.11 ms, p99 0.54 ms, 6.4K txn/s |

Design decisions worth defending:
- **At-least-once, not exactly-once:** flush outputs, then commit offsets about once a second. A crash replays up to a second of input, and the idempotent store makes that safe.
- **One ordered partition:** transaction *k+1*'s features depend on *k*. Scaling out needs account-sharded state with a two-phase lookup, because every transaction touches two accounts.
- **One shared `derive_features` function** turns window aggregates into model inputs for the in-memory engine, the Redis worker and the API, so derived features cannot drift apart.

## Ring mining and investigator console
`ringbreaker rings` groups suspicious transactions into rings, classifies their shape, explains each
transaction with exact TreeSHAP reasons ("Sender has moved out 7,669x what it received in the last
hour"), and writes case files that `ringbreaker console` serves as a web UI: a ring queue sorted by
risk, a force-laid money-flow graph (edge width = amount, colour = score), and a time-ordered
transaction list with reasons.

| Test split | Alerts | Rings to review | Edge F1: alerts → ring-flagged | Precision | Recall | Rings mostly laundering |
|---|---:|---:|---:|---:|---:|---:|
| IBM AMLworld HI-Small | 1,137 | 151 | 0.664 → **0.717** | 0.857 → 0.902 | 0.542 → 0.596 | 90% |
| Simulator, 600 operations | 1,183 | 59 | 0.986 → 0.992 | 0.993 → 0.995 | 0.979 → 0.989 | 100% |

On the simulator, where operations are known exactly (104 test operations), shape detection is
right for all 17 chains and all 13 cycles, and 13 of 15 scatter-gathers.

**Read these numbers carefully**
- **On HI-Small the F1 gain is uncertain.** On *validation* the same rule moved F1 only 0.599 → 0.605;
  on test, 0.664 → 0.717. The defensible claim is "no worse, and ~7x fewer items to review".
- **Most laundering transactions in HI-Small are not in a visible multi-transaction ring.** Linking
  the true labels the same way (checked on validation), 72% of "operations" are a single transaction.
  That caps what ring mining can show there, and rings lose some recall on lone laundering
  transactions. Operations on HI-Small are a proxy; the raw AMLworld patterns file would be exact.
- **The simulator is easy** (B2 already reaches F1 0.986), so its ring numbers show the pipeline
  works, not that real mule rings are this separable.
- **Shared accounts merge operations:** the simulator's shared exchange sink fused several operations
  into one 740-transaction ring, and cycle search is skipped above 400 transactions.
- **TreeSHAP explains the model, not the world.** A reason says what pushed a score up, not that it is causal.

## Reproduce
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev,serve]" torch
.venv/bin/pytest -q                                    # unit, parity, Redis and API tests
# get HI-Small_Trans.csv (Kaggle: "IBM Transactions for Anti Money Laundering (AML)") into data/raw/
.venv/bin/ringbreaker baselines --raw data/raw/HI-Small_Trans.csv            # B0/B1/B2, ~3 min
.venv/bin/ringbreaker gnn --raw data/raw/HI-Small_Trans.csv --epochs 20      # GNN + hybrid, ~30 min on an RTX 3050
.venv/bin/ringbreaker rings --features data/processed/HI-Small_Trans.features.parquet --dataset HI-Small
.venv/bin/ringbreaker console --cases reports/rings/HI-Small.cases.json      # http://127.0.0.1:8001
.venv/bin/ringbreaker simulate --out data/raw/sim_upi.csv                    # no real data needed
```
Everything runs on a 14 GB laptop. The Redis and API tests need a Redis at `REDIS_URL` and skip otherwise.

## Repository map
| Area | Files |
|---|---|
| Data, UPI-style simulator with labelled mule operations | `data.py`, `simulate.py` |
| Point-in-time features (offline) and the streaming engine (online) | `features.py`, `online.py` |
| Baselines: rules, LightGBM, imbalance-aware metrics | `rules.py`, `baselines.py`, `evaluate.py` |
| Causal temporal GNN, stacking with out-of-fold outputs | `gnn.py`, `gnn_run.py` |
| Redis feature store (Lua), model bundle, FastAPI service, Kafka worker, replay | `store.py`, `model.py`, `service.py`, `worker.py`, `replay.py` |
| Ring mining, TreeSHAP reasons, console | `rings.py`, `ring_run.py`, `explain.py`, `console.py`, `static/` |
| Seeds and confidence intervals | `multiseed.py`, `stats.py` |
| Compose stack, Dockerfile, scripts | `docker-compose.yml`, `Dockerfile`, `scripts/` |

Python sources live in `src/ringbreaker/` (about 3,000 lines) with about 550 lines of tests.

## Known limitations
- **Single seed** for most numbers above; multi-seed runs and bootstrap confidence intervals are in progress (`ringbreaker seeds`, `ringbreaker ci`).
- The simulator's laundering is easier to separate than real data; use it for pipeline tests and ring-shape checks, not headline numbers.
- Only HI-Small has been run; LI-Small and the Medium/Large sets are not.
- Streaming runs one ordered partition and one worker (~10K txn/s). Redis holds 7 days of events per account in memory.
- Only the LightGBM model is served online; the GNN needs neighbour sampling at request time and is not wired into the stream.
- Redpanda here is the single-node dev container: the Compose file is a demo, not a production deployment (no auth, replication or persistence tuning).
- Worker latency was measured at 2,000 txn/s once, before the Lua rewrite; the tail is not characterised.
- The console is read-only over a precomputed case file: no live feed, case management or analyst feedback loop.
- The concurrent API handles requests in arrival order, so use the Kafka path when exact point-in-time parity matters.

## Roadmap
1. ✅ Loader, simulator, point-in-time features, B0/B1/B2
2. ✅ Causal temporal GNN, out-of-fold stacking, hybrid
3. ✅ Real-time scoring: parity-tested online engine, Redpanda, Redis, FastAPI, Docker Compose, Prometheus metrics
4. ✅ Ring mining, TreeSHAP explanations, investigator console
5. 🟡 Multi-seed confidence intervals and bootstrap CIs
6. ⬜ LI-Small, drift experiments, Grafana dashboards, live feed into the console
7. ⬜ Write-up and demo

## License
Apache-2.0
