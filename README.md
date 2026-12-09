<div align="center">

<img src="docs/banner.svg" alt="RingBreaker: real-time mule-account and money-laundering-ring detection" width="100%">

<br>

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-causal%20GNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](src/ringbreaker/gnn.py)
[![LightGBM](https://img.shields.io/badge/LightGBM-B1%20%2F%20B2-02A388?style=for-the-badge)](src/ringbreaker/baselines.py)
[![Kafka API](https://img.shields.io/badge/Redpanda-Kafka%20API-E2003B?style=for-the-badge&logo=apachekafka&logoColor=white)](docker-compose.yml)
[![Redis](https://img.shields.io/badge/Redis-Lua%20state-DC382D?style=for-the-badge&logo=redis&logoColor=white)](src/ringbreaker/store.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?style=for-the-badge&logo=fastapi&logoColor=white)](src/ringbreaker/service.py)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](docker-compose.yml)
[![CI](https://img.shields.io/github/actions/workflow/status/Kushagra514/ringbreaker/ci.yml?branch=main&style=for-the-badge&label=tests)](https://github.com/Kushagra514/ringbreaker/actions)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=for-the-badge)](LICENSE)

**[Results](#-results-at-a-glance) · [Architecture](#-architecture) · [What is hard here](#-what-is-technically-interesting) · [Streaming](#-streaming-service) · [Rings & console](#-ring-mining-and-investigator-console) · [Now](#-currently-working-on) · [Scope](#-scope) · [Reproduce](#-reproduce)**

</div>

> [!NOTE]
> **In one paragraph.** RingBreaker takes a stream of payments and answers three questions: *is this
> transaction part of a laundering operation, what does the whole operation look like, and why did the
> model think so?* It covers the full path: leakage-free features, a causal temporal GNN, a
> Kafka → Redis → LightGBM service whose scores are **bit-identical** to the offline pipeline, ring mining
> with cycle search, TreeSHAP reasons, and a web console. Every number below comes with its caveat.

<img src="docs/stats.svg" alt="~10K txn/s, 1.4 ms p50, 0.0 max score diff, 7.5x fewer items to review" width="100%">

## 🎯 Why this problem
UPI-linked fraud reached about 28 lakh cases in 2025, and regulators (RBI MuleHunter.AI, NPCI) are
pushing banks toward ML detection of *mule accounts*: accounts that receive scam money and pass it on
within minutes. A single-transaction rule cannot see this. The signal is relational: many unrelated
payers in, almost everything out again, through chains, fan-outs and cycles. And the decision has to
be made in tens of milliseconds, on a stream, using only what has already happened.

## 🖥️ The investigator console
<p align="center"><img src="docs/console.jpg" alt="Console showing a 77-transaction cycle ring on IBM AMLworld HI-Small" width="88%"></p>

A ring queue sorted by risk, a force-laid money-flow graph (edge width = amount, colour = score), and a
time-ordered transaction list where each row says *why* it scored high, in words
("Sender has moved out 7,669x what it received in the last hour"). The ring above is a real
77-transaction cycle on IBM AMLworld HI-Small.

## 📊 Results at a glance
Strict **temporal** test split (last 20% of the timeline) of IBM AMLworld **HI-Small**: 5.08M
transactions, 0.177% laundering. Alert thresholds are chosen on validation and applied unchanged to
test. Figures are the **mean of 5 seeds** (± one standard deviation across seeds). Intervals on differences are 95% paired block-bootstrap intervals over the test period (6-hour blocks, 1,000 resamples). Seeds change the models, not the split, and only HI-Small has been run.

<img src="docs/f1_chart.svg" alt="Minority-class F1, mean of 5 seeds: rules 0.018, B1 0.499, B2 0.672, GNN 0.613, hybrid 0.682, rings 0.723" width="100%">

| Question | Answer |
|---|---|
| How much do relational features matter? | Rules → velocity → graph features: minority F1 **0.02 → 0.50 → 0.67**. Graph features add **+0.173** F1 (95% CI +0.130 to +0.213) |
| Does a GNN beat hand-built graph features? | **No, not alone**: 0.613 ± 0.028 vs 0.672 ± 0.008, a paired gap of −0.057 (−0.089 to −0.015). It needs no feature engineering and it is *causal* (it only sees earlier transactions), so it could run live, but it does not replace the features. The 0.642 I first reported from one seed was its best seed |
| Does stacking GNN + LightGBM help? | Marginally: +0.010 F1 (95% CI +0.002 to +0.019). That is smaller than the hybrid's own seed-to-seed spread (sd 0.016), so call it a small gain at best |
| Is the live service faithful to the offline model? | **Bit-exact**: 100,000 real transactions through Kafka → Redis → LightGBM score identically to offline batch (max abs diff 0.0) |
| How fast? | **~10K txn/s** per worker; `/score` p50 **1.4 ms**, p99 3.0 ms (one process) |
| Do rings help an investigator? | 1,137 alerts collapse into **151 rings** (seed 7). Ring-flagged F1 0.672 → **0.723**, +0.050 (95% CI +0.040 to +0.061); the rule was tuned on validation, where the gain was far smaller (see below) |

### The busy period vs the tail
HI-Small's test window has a near-empty tail: after 11 Sep 2022 normal traffic almost stops while laundering carries on, so **36% of test positives (655 of 1,798) sit in just 1,108 rows**, and every model scores far higher there. The busy period is the more realistic number.

| Model (mean of 5 seeds) | F1 overall | F1 busy period (1,014,774 rows, 1,143 positives) | F1 tail (1,108 rows, 655 positives) |
|---|---:|---:|---:|
| B1 LightGBM, velocity features | 0.499 | 0.332 | 0.751 |
| B2 LightGBM + graph features | 0.672 | 0.544 | 0.860 |
| M1 causal temporal GNN | 0.613 | 0.439 | 0.898 |
| M2c hybrid | 0.682 | 0.551 | 0.875 |
| B2 + ring mining | 0.723 | 0.590 | 0.901 |

Read the overall column with that in mind: on the busy period B2 reaches 0.54 and 0.59 with rings. The GNN alone is the best model on the tail but clearly behind on the busy period.

<details>
<summary><b>Full model comparison table</b></summary>

| Model (mean of 5 seeds) | PR-AUC | Minority F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| B0 rules engine | 0.006 | 0.018 | 0.009 | 0.167 |
| B1 LightGBM, velocity features | 0.496 | 0.499 ± 0.007 | 0.755 | 0.373 |
| B2 LightGBM + graph features | 0.675 | 0.672 ± 0.008 | 0.876 | 0.545 |
| M1 causal temporal GNN (alone) | 0.608 | 0.613 ± 0.028 | 0.677 | 0.564 |
| M2a hybrid: B2 + GNN score + embedding PCs | 0.648 | 0.654 ± 0.019 | 0.813 | 0.549 |
| M2b hybrid: B2 + raw GNN score | 0.664 | 0.661 ± 0.016 | 0.839 | 0.546 |
| M2c hybrid: B2 + percentile-normalised GNN score | **0.685** | **0.682 ± 0.016** | 0.861 | 0.567 |

For reference, the Multi-GNN paper reports minority F1 57.2% for its adapted GIN on this dataset.
That is **not** a like-for-like comparison: the paper's setup lets test edges see neighbours from the
whole graph including later transactions, and uses different splits. Ours only ever sees the past.
</details>

### Does it hold on LI-Small, which has fewer laundering cases?
LI-Small is the same simulator with a lower laundering rate: 6.92M transactions, **0.052% laundering** (HI-Small is 0.177%), and only 925 positives in the temporal test split. Same pipeline, same 60/20/20 split, same 5 seeds for LightGBM and ring mining. **The GNN and hybrid were not run on it**: the machine's GPU driver stopped working after a kernel update, and 20 epochs plus out-of-fold models on CPU were not practical.

| Mean of 5 seeds | HI-Small F1 | LI-Small F1 | LI-Small busy period / tail |
|---|---:|---:|---:|
| B1 LightGBM, velocity features | 0.499 | 0.182 ± 0.009 | 0.114 / 0.661 |
| B2 LightGBM + graph features | 0.672 | 0.337 ± 0.015 | 0.245 / 0.756 |
| B2 + ring mining | 0.723 | 0.378 ± 0.013 | 0.255 / 0.860 |

- **The ordering holds, the level does not.** Graph features still add a clear gain over velocity features (+0.154 F1, 95% CI +0.128 to +0.184), but F1 roughly halves. Recall is the casualty: B2 finds about 22% of laundering transactions (precision 0.71), against 55% on HI-Small.
- **Ring mining helps less than the headline suggests.** Overall F1 rises +0.043 (CI +0.015 to +0.074), and precision from 0.71 to 0.84, but nearly all of it is in the near-empty tail (0.756 to 0.860). In the busy period it is 0.245 to 0.255, a gain of about +0.01. Rings also do not cover more laundering operations than plain alerts do (operations at least half covered: 12.0% by alerts, 10.3% by rings, seed 7). What it does do is shrink the review queue, from 239 alerts to 47 rings, 70% of them mostly laundering.
- **The intervals are wider.** Seed-to-seed spread for B2 is 0.015 F1 against 0.008 on HI-Small, and the test period holds few positives, so treat small differences as unresolved.
- **Raw output:** `reports/li-small/multiseed_LI-Small.json`, `reports/rings_LI-Small.json`.

## 🏗️ Architecture
<img src="docs/architecture.svg" alt="Offline training, online streaming service and investigation pipeline" width="100%">

## 🔬 What is technically interesting

<table>
<tr>
<td width="50%" valign="top">

**1. Point-in-time features on 5M rows in 4.7 GB**
Every feature (1h/24h/7d counts, sums, distinct counterparties, pass-through ratio, pair history,
reverse edges, account age) uses only strictly earlier events. Rolling windows in polars ran out of
memory, so features use prefix sums and as-of joins in exact int64 cents, on a 14 GB laptop.

</td>
<td width="50%" valign="top">

**2. Train/serve parity as a tested invariant**
The online engine, the Redis store and the offline pipeline must produce the same 47 numbers. The
test found two real skew bugs (float32 rounding order; float prefix-sum drift vs running totals),
both fixed with exact integer cents. End to end: scores read from the Kafka `scores` topic equal
offline batch scores on 100K real transactions.

</td>
</tr>
<tr>
<td valign="top">

**3. Redis state as timestamped events, not counters**
Features are queries "events strictly before *t*" (`ZRANGEBYSCORE ... (t`). So the pipeline is
**idempotent** (a redelivered Kafka message re-adds the same member at the same score), same-minute
events stay invisible to each other as offline, and late events get correct features within the
7-day retention. One Lua script per transaction (reads, then writes, atomic, one round trip)
doubled worker throughput from 5.4K to ~10K txn/s.

</td>
<td valign="top">

**4. A causal temporal GNN, not the paper's transductive one**
Last-K earlier neighbours per direction, 2 hops, separate weights for in/out edges (reverse message
passing), mean/max/log-count aggregation, a vectorised `searchsorted` sampler, trained on one laptop
GPU. A unit test asserts the sampler never returns a non-earlier edge.

</td>
</tr>
<tr>
<td valign="top">

**5. Stacking without label leakage**
GNN outputs for the LightGBM training period come from out-of-fold models. Embeddings from different
GNNs live in different latent spaces and raw scores shift between weaker OOF models and the final
one, so the best variant (M2c) maps each score to a percentile of its own reference distribution.
M2a/M2b stay as ablations.

</td>
<td valign="top">

**6. Ring mining that respects time**
Suspicious transactions link when they share an account within a time gap, which stops plain
connected components from fusing unrelated activity through any busy account. A bounded,
time-respecting DFS finds cycles; rules label rings `cycle`, `scatter-gather`, `fan-in`, `fan-out`
or `chain`.

</td>
</tr>
</table>

**7. Evaluation that does not flatter the model.** Strict temporal split, thresholds fixed on
validation, PR-AUC and minority-class F1 rather than accuracy or ROC-AUC (ROC-AUC is 0.983 for the
weak B1 model whose F1 is 0.49), and every caveat written next to the number it qualifies.

## ⚡ Streaming service
```bash
docker compose up -d --build          # Redis, Redpanda, topics, API :8000, worker :9100/metrics
ringbreaker replay --raw data/raw/HI-Small_Trans.csv --limit 100000 --rate 2000
curl -s localhost:9100/metrics | grep rb_worker_txns_total
python scripts/load_test_api.py --raw data/raw/HI-Small_Trans.csv --n 20000 --concurrency 32
```

Optional dashboards: `docker compose --profile monitoring up -d` adds Prometheus (`:9090`) and Grafana (`:3000`, local only, anonymous viewer) with a provisioned **RingBreaker streaming overview** dashboard: throughput, alert rate and fraction, consumer lag, end-to-end and batch latency percentiles, API `/score` latency and bad-message count. Checked against a live 2,000 to 3,000 txn/s replay. Four drift panels (score PSI, alert rate vs reference, log-amount PSI, unseen payment formats) are described in the next section.

| Measurement (12-core laptop, B2 model) | Result |
|---|---|
| Parity: 100K real txns through Kafka → worker → Redis → LightGBM vs offline | **identical** (max abs diff 0.0) |
| Worker throughput, one process, unthrottled replay | **~10K txn/s** (was 5.4K/s with ~15 Redis commands per txn) |
| Worker end-to-end latency at 2,000 txn/s | mean 32.6 ms (measured before the Lua rewrite, not repeated) |
| `POST /score`, concurrency 1 | p50 1.4 ms, p95 2.1 ms, p99 3.0 ms, 667 req/s |
| `POST /score`, concurrency 32 | 633 req/s, p50 33 ms: queueing on one Python process, not slower work |
| In-process scorer (`serve-bench`, no network or Redis) | p50 0.11 ms, p99 0.54 ms, 6.4K txn/s |

<details>
<summary><b>Design decisions worth defending</b></summary>

- **At-least-once, not exactly-once:** flush outputs, then commit offsets about once a second. A crash replays up to a second of input and the idempotent store makes that safe.
- **One ordered partition:** transaction *k+1*'s features depend on *k*. Scaling out needs account-sharded state with a two-phase lookup, because every transaction touches two accounts.
- **One shared `derive_features`** turns window aggregates into model inputs for the in-memory engine, the Redis worker and the API, so derived features cannot drift apart.
</details>

## 🕸️ Ring mining and investigator console
`ringbreaker rings` groups suspicious transactions into rings, classifies their shape, explains each
transaction with exact TreeSHAP reasons and writes case files; `ringbreaker console` serves them.

**Live view.** With the streaming stack running, `docker compose --profile console up -d` serves the console on `:8001` with a **Live** tab: the worker's `alerts` topic is consumed (without committing offsets) and alerts that share accounts within a 24-hour event-time window are grouped into emerging rings with the same graph and transaction view. Alerts now carry the transaction (time, accounts, amount) so no lookup is needed. Replaying the first 700,000 HI-Small transactions produced 46 alerts and 5 clusters (fan-outs and small groups). `ringbreaker console --live-brokers localhost:19092` does the same outside Docker, with or without `--cases`.

| Test split | Alerts | Rings to review | Edge F1: alerts → ring-flagged | Precision | Recall | Rings mostly laundering |
|---|---:|---:|---:|---:|---:|---:|
| IBM AMLworld HI-Small (F1, precision, recall: mean of 5 seeds; alerts, rings: seed 7) | 1,137 | 151 | 0.672 → **0.723** | 0.876 → 0.912 | 0.545 → 0.598 | 90% |
| IBM AMLworld LI-Small (F1, precision, recall: mean of 5 seeds; alerts, rings: seed 7) | 239 | 47 | 0.337 → **0.378** | 0.713 → 0.839 | 0.223 → 0.244 | 70% |
| Simulator, 600 operations | 1,183 | 59 | 0.986 → 0.992 | 0.993 → 0.995 | 0.979 → 0.989 | 100% |

On the simulator, where operations are known exactly (104 test operations), shape detection is right
for all 17 chains, all 13 cycles, and 13 of 15 scatter-gathers.

> [!WARNING]
> **Read these numbers carefully.**
> - **The F1 gain is not stable across periods.** The ring parameters were tuned on validation, where the same rule moved F1 only 0.599 → 0.605 (seed 7). On test it is 0.672 → 0.723 over 5 seeds (+0.050, 95% CI +0.040 to +0.061); that interval reflects test-period sampling, not the choice of ring parameters. The defensible claim is "no worse, and ~7x fewer items to review".
> - **Most laundering transactions in HI-Small are not in a visible multi-transaction ring.** Linking the true labels the same way (checked on validation), 72% of "operations" are a single transaction. That caps what ring mining can show there, and rings lose some recall on lone laundering transactions. Operations on HI-Small are a proxy; the raw AMLworld patterns file would be exact.
> - **The simulator is easy** (B2 already reaches F1 0.986), so its ring numbers show the pipeline works, not that real mule rings are this separable.
> - **Shared accounts merge operations:** the simulator's shared exchange sink fused several operations into one 740-transaction ring, and cycle search is skipped above 400 transactions.
> - **TreeSHAP explains the model, not the world.** A reason says what pushed a score up, not that it is causal.

## 📉 Drift: does the monitor notice when the model is about to fail?
Fraud labels arrive weeks late, so a model can degrade for a long time with every dashboard green. The worker therefore tracks four **label-free** signals over its last ~5,000 transactions against a reference taken from the validation period: PSI of the score, the alert rate relative to the reference alert rate, PSI of the log-amount input, and the share of payments in a payment format never seen in training. (PSI under 0.1 is read as stable, over 0.25 as shifted.)

To test it I perturbed the real HI-Small test stream from midnight on 9 Sep, rebuilt every feature with the real pipeline, and scored with the B2 model, then compared what the monitors saw with what the shift cost in F1 (which a live system could not see). Numbers are for the busy period after the onset; the alarm columns count 6-hour windows (8 after the onset).

| Shift (from the onset) | F1 after onset (precision / recall) | Alert rate vs reference | Score PSI > 0.25 | Log-amount PSI > 0.25 | Unseen format > 1% | First alarm |
|---|---|---:|---:|---:|---:|---|
| None (control) | 0.556 (0.77 / 0.43) | 0.95x | 0 / 8 | 0 / 8 | 0 / 8 | none, no false alarms |
| All amounts 3x larger | **0.143** (0.10 / 0.29) | 5.0x | 0 / 8 | 3 / 8 | 0 / 8 | after 6 h |
| 40% of payments in an unseen format | 0.508 (0.83 / 0.37) | 0.75x | 0 / 8 | 0 / 8 | 8 / 8 | immediately |
| 30% of payers become brand-new accounts | **0.104** (0.06 / 0.41) | 11.5x | 8 / 8 | 0 / 8 | 0 / 8 | immediately |

What this says:
- **The score alone is not enough.** Score PSI caught one of three shifts. Tripling amounts cut F1 from 0.56 to 0.14 and the score PSI stayed under the alarm line, because 99.8% of transactions are legitimate and barely move; only the rare, high-score tail does. That is why the input monitors exist.
- **Together the monitors flagged all three shifts, with no alarm in the control** (0 of 10 windows).
- **Amount drift is the weakest signal.** Log-amount PSI crossed 0.25 in only 3 of 8 windows (it crossed the 0.10 warning level in 7 of 8, but one control window also reached 0.13). Amounts are heavy-tailed, so a 3x shift moves few values across a bin edge. The alert-rate ratio (5x) was the clearer signal here, but it is noisy per window (0.3x to 3.1x in the control), so it is shown for reading, not alarmed on.
- **Per-feature PSI against validation is not usable as an alarm.** Age and weekday features "drift" enormously in the control run (PSI 6 to 9) because accounts age and the calendar moves on. The experiment reports feature PSI *above the control's* instead.

Caveats: one synthetic perturbation per type, one perturbation seed, one dataset, and 6-hour windows over only ~2.5 busy days, so the counts are small. The shifts are my own constructions, not observed real-world drift. Replaying a slice from the middle of the stream makes the score PSI read high even when nothing changed, because those accounts have no history in Redis; the input monitors do not have that problem. Reproduce with `ringbreaker drift --raw data/raw/HI-Small_Trans.csv --features data/processed/HI-Small_Trans.features.parquet`; results are in `reports/drift_HI-Small.json`.

## 🚧 Currently working on

| Status | Work | Detail |
|---|---|---|
| ✅ done | **Multi-seed confidence intervals** | 5 seeds for LightGBM, GNN and hybrid, plus a paired block bootstrap over the test period (`ringbreaker seeds`, `ringbreaker ci`). Results are in the tables above; raw output is `reports/multiseed_HI-Small.json` |
| ✅ done | **A dataset quirk in the HI-Small test period** | Normal traffic nearly stops after 10 Sep while laundering carries on. Metrics are now reported separately for the busy period and the tail (see above) |
| 🟡 partly done | **LI-Small** | LightGBM, rings and intervals done (section above). GNN and hybrid not run (GPU driver down) |
| ⬜ blocked | **HI-Medium (31.9M transactions)** | Does not fit in 14 GB RAM: the pipeline is in-memory, and measured peaks on LI-Small (3.8 GB to load, 7.5 GB to build features for 6.9M rows) scale to roughly 17 GB and 34 GB here; it was OOM-killed at a 9 GB cap while loading. Needs account-sharded feature building plus out-of-core or negative-subsampled training, or a 64 GB machine. A slice small enough to fit (under 4 days) would starve the 7-day features, so none was run |
| ✅ done | **Grafana dashboard** | Provisioned Prometheus + Grafana profile in `docker-compose.yml`, config in `monitoring/` |
| ✅ done | **Drift experiments** | Label-free monitors in the worker, four dashboard panels, and a perturbation experiment on the test stream (section above). Not done: automatic retraining or alert routing |
| ✅ done | **Live feed into the console** | A Live tab groups the worker's alerts into emerging rings as they stream in (`live.py`). Not done: live clusters show scores only, with no per-transaction reasons |

## 🧭 Scope
| In scope | Out of scope |
|---|---|
| Detecting laundering transactions, accounts and rings on tabular payment graphs | Real bank data (AMLworld is synthetic; the UPI-style simulator is mine) |
| Point-in-time features, a causal GNN, a streaming scorer with tested parity | KYC / identity, sanctions screening, suspicious-transaction report filing |
| Investigator tooling: ring queue, graph, per-transaction reasons | Case management, analyst feedback loops, model governance |
| Honest evaluation: temporal splits, seeds, confidence intervals, caveats | Production hardening: auth, HA, multi-partition scale-out, GNN online serving |

## 🧩 Part of a series
RingBreaker is the first of three industry-style ML systems projects, each built end to end rather
than as a notebook.

| Project | Problem | Planned scope | Status |
|---|---|---|---|
| **RingBreaker** (this repo) | Real-time laundering-ring detection on payment graphs | Features, causal GNN, streaming service, ring mining, console | ✅ built, hardening |
| **Downshift** | Serving LLM quality at small-model cost | Distil a large model into a small one, then a conformal-prediction cascade that defers to the big model only when the small one is uncertain, with cost/latency/quality curves | ⬜ planned |
| **Encore** | Recommendation at industry scale | Multi-stage retrieval → ranking → re-ranking plus a generative (Semantic-ID) recommender, evaluated on Yandex Yambda | ⬜ planned |

## 🔁 Reproduce
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev,serve]" torch
.venv/bin/pytest -q                                    # unit, parity, Redis and API tests
# get HI-Small_Trans.csv (Kaggle: "IBM Transactions for Anti Money Laundering (AML)") into data/raw/
.venv/bin/ringbreaker baselines --raw data/raw/HI-Small_Trans.csv            # B0/B1/B2, ~3 min
.venv/bin/ringbreaker gnn --raw data/raw/HI-Small_Trans.csv --epochs 20      # GNN + hybrid, ~30 min on an RTX 3050
.venv/bin/ringbreaker rings --features data/processed/HI-Small_Trans.features.parquet --dataset HI-Small
.venv/bin/ringbreaker console --cases reports/rings/HI-Small.cases.json      # http://127.0.0.1:8001
.venv/bin/ringbreaker simulate --out data/raw/sim_upi.csv                    # no real data needed
python scripts/make_figures.py                                               # regenerate the README figures
```
Everything runs on a 14 GB laptop. The Redis and API tests need a Redis at `REDIS_URL` and skip otherwise.

<details>
<summary><b>Repository map</b></summary>

| Area | Files in `src/ringbreaker/` |
|---|---|
| Data, UPI-style simulator with labelled mule operations | `data.py`, `simulate.py` |
| Point-in-time features (offline) and the streaming engine (online) | `features.py`, `online.py` |
| Baselines: rules, LightGBM, imbalance-aware metrics | `rules.py`, `baselines.py`, `evaluate.py` |
| Causal temporal GNN, stacking with out-of-fold outputs | `gnn.py`, `gnn_run.py` |
| Redis feature store (Lua), model bundle, FastAPI service, Kafka worker, replay | `store.py`, `model.py`, `service.py`, `worker.py`, `replay.py` |
| Ring mining, TreeSHAP reasons, console | `rings.py`, `ring_run.py`, `explain.py`, `console.py`, `static/` |
| Seeds and confidence intervals | `multiseed.py`, `stats.py` |
| Drift monitoring and experiment | `drift.py`, `monitoring/` |

Plus `docker-compose.yml`, `Dockerfile`, `scripts/` and `tests/` (about 3,000 lines of source, about 550 of tests).
</details>

<details>
<summary><b>Known limitations</b></summary>

- **Five seeds, one dataset, one split.** Intervals cover seed variation and test-period sampling, not a different dataset or time split. The tail effect above inflates every overall F1.
- The simulator's laundering is easier to separate than real data: use it for pipeline tests and ring-shape checks, not headline numbers.
- Only HI-Small and LI-Small have been run, and the GNN and hybrid only on HI-Small. The Medium and Large sets are not run: the feature pipeline holds everything in memory and needs roughly 1.1 KB per transaction at peak (7.5 GB for 6.9M rows), so HI-Medium would need about 34 GB.
- Streaming runs one ordered partition and one worker (~10K txn/s). Redis holds 7 days of events per account in memory.
- Only the LightGBM model is served online; the GNN needs neighbour sampling at request time and is not wired into the stream.
- Redpanda is the single-node dev container: the Compose file is a demo, not a production deployment (no auth, replication or persistence tuning).
- Worker latency was measured at 2,000 txn/s once, before the Lua rewrite; the tail is not characterised.
- The console is read-only: no case management or analyst feedback loop. Its live view shows scores but no per-transaction reasons (the worker does not publish feature rows for TreeSHAP), groups alerts only by shared accounts in a time window, and was checked on a ~46-alert replay, not at volume.
- The concurrent API handles requests in arrival order, so use the Kafka path when exact point-in-time parity matters.
</details>

## 📜 License
Apache-2.0, see [LICENSE](LICENSE).
