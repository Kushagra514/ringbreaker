# RingBreaker

Real-time mule-account and money-laundering-ring detection on payment graphs.

**Status: Milestone 1 of 6. Data pipeline, point-in-time features, baselines.**
Streaming, GNN, investigator console and drift experiments come next (see roadmap).

## Why
UPI-linked fraud reached about 28 lakh cases in 2025, and regulators (RBI MuleHunter.AI, NPCI)
are pushing banks toward ML detection of *mule accounts*: accounts that receive scam money and
pass it on within minutes. Single-transaction rules miss these because the signal is
relational. An account receives from many unrelated payers and forwards almost everything out
again, through chains, fan-outs and cycles.

## What works today
| Piece | File |
|---|---|
| Loader for the IBM **AMLworld** CSV format (HI/LI-Small/Medium/Large), with currency normalisation | `src/ringbreaker/data.py` |
| **UPI-style simulator** in the same format. Scam collection, layering chains, scatter-gather and cycles, plus legitimate look-alikes (merchants, payroll) and recruited mules | `src/ringbreaker/simulate.py` |
| **Point-in-time features**: 1h/24h/7d send/receive velocity, distinct counterparties, pass-through ratio, pair history, reverse edges, account age. O(n log n) time and O(n) memory via prefix sums and as-of joins | `src/ringbreaker/features.py` |
| Strict **temporal split** (60/20/20 by time) | `src/ringbreaker/data.py` |
| **B0** rules engine, **B1** LightGBM on velocity features, **B2** LightGBM + graph/relational features | `src/ringbreaker/rules.py`, `baselines.py` |
| Imbalance-aware evaluation: PR-AUC, minority F1 at a val-chosen threshold, precision@k | `src/ringbreaker/evaluate.py` |
| Tests: brute-force feature check, **no-future-leakage test**, split ordering, metrics | `tests/` |

## Quickstart
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/ringbreaker simulate --out data/raw/sim_upi.csv
.venv/bin/ringbreaker baselines --raw data/raw/sim_upi.csv
```
For the real benchmark, download `HI-Small_Trans.csv` from the Kaggle dataset
"IBM Transactions for Anti Money Laundering (AML)" into `data/raw/`, then:
```bash
.venv/bin/ringbreaker baselines --raw data/raw/HI-Small_Trans.csv
```

## Results so far (simulated data, 981K transactions, 20K accounts, 30 days)
| Model | PR-AUC | Minority F1 | Precision | Recall | Precision@k |
|---|---:|---:|---:|---:|---:|
| B0 rules | 0.233 | 0.316 | 0.678 | 0.206 | 0.253 |
| B1 LightGBM, velocity | 0.951 | 0.896 | 0.881 | 0.912 | 0.897 |
| B2 LightGBM + graph features | 0.976 | 0.947 | 0.983 | 0.912 | 0.943 |

Feature build takes 13 s, each model trains in about 30 s, and inference costs about 6 µs per transaction (batch). Peak RAM is 2.4 GB.

**Honest caveat:** the simulator is currently too easy. The top features are the transaction
amount and round-number amounts, because simulated laundering amounts are much larger than
everyday UPI payments. Treat these numbers as a pipeline check, not a claim. The headline
benchmark will be AMLworld HI-Small. The Multi-GNN paper reports minority F1 rising from 28.7%
to 57.2% there with its GNN adaptations. Making the simulator realistic (amounts matched to
normal traffic, adaptive fraudsters) is milestone 5.

## Roadmap
1. ✅ Loader, simulator, point-in-time features, B0/B1/B2 baselines
2. Run on HI-Small, then a temporal GNN (PyG; reverse message passing, port numbering, edge updates), then a hybrid GNN-embeddings→LightGBM model
3. Streaming: Redpanda → stream feature engine → Redis/Feast → scoring API (p99 target < 50 ms), plus a train/serve parity test
4. Ring detection (community + temporal cycle mining), investigator console, SHAP + subgraph explanations
5. Realistic simulator, drift experiments, monitoring (Prometheus/Grafana)
6. `docker compose up` demo, write-up
