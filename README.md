# RingBreaker

Real-time mule-account and money-laundering-ring detection on payment graphs.

**Status: milestones 1, 2 and the core of 3 done** (features, baselines, causal GNN, hybrid,
real-time scorer with a training/serving parity test). Streaming infra, ring mining, the
investigator console and drift experiments are next (see roadmap).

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
| Real-time scorer and latency benchmark | `scorer.py` |

Design choices worth defending:
- **Why a causal GNN, not the paper's transductive one:** a live system cannot see future transactions.
- **Why out-of-fold GNN outputs for stacking:** a GNN scored on its own training edges would make LightGBM over-trust it.
- **Why exact integer cents for sums:** float prefix sums lose precision as totals grow, and online running totals drift differently, so floats can never match across the two paths.
- **Why PR-AUC and F1, not accuracy or ROC-AUC:** at a 0.18% base rate, ROC-AUC is ~0.98 even for weak models (B1 has 0.983 and an F1 of 0.49).

## Quickstart
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev]" torch
.venv/bin/pytest -q                                   # 12 tests
# get HI-Small_Trans.csv (Kaggle: "IBM Transactions for Anti Money Laundering (AML)") into data/raw/
.venv/bin/ringbreaker baselines --raw data/raw/HI-Small_Trans.csv
.venv/bin/ringbreaker gnn --raw data/raw/HI-Small_Trans.csv --epochs 20
.venv/bin/ringbreaker serve-bench --raw data/raw/HI-Small_Trans.csv
# or without the real data:
.venv/bin/ringbreaker simulate --out data/raw/sim_upi.csv
```
Runs on a 14 GB laptop: baselines about 3 min, GNN + hybrid about 30 min on an RTX 3050 (6 GB).

## Known limitations
- Single seed per model, so no confidence intervals yet. Adding multi-seed runs is next.
- Simulator laundering amounts are easier to separate than real data; use it for pipeline tests
  and drift experiments, not headline numbers.
- Serving numbers are in-process, without network, Redis or a feature store in the loop.
- Only HI-Small so far; LI-Small and the Medium/Large sets are not run.

## Roadmap
1. ✅ Loader, simulator, point-in-time features, B0/B1/B2
2. ✅ Causal temporal GNN, out-of-fold stacking, hybrid
3. 🟡 Real-time scoring: ✅ online engine + parity tests + latency benchmark; ⬜ Redpanda stream, Redis/Feast state, FastAPI service, Docker Compose
4. ⬜ Ring detection (communities + temporal cycle mining), SHAP / subgraph explanations, investigator console
5. ⬜ Multi-seed confidence intervals, LI-Small, realistic simulator, drift experiments, monitoring (Prometheus/Grafana)
6. ⬜ Demo, write-up
