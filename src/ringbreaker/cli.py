"""Command line: `ringbreaker simulate ...` and `ringbreaker baselines ...`."""

from __future__ import annotations

import argparse
import json
import time

from .baselines import run_baselines
from .simulate import SimConfig, simulate, write_csv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ringbreaker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sim = sub.add_parser("simulate", help="generate a UPI-style AMLworld-format CSV")
    sim.add_argument("--out", required=True)
    sim.add_argument("--accounts", type=int, default=SimConfig.n_accounts)
    sim.add_argument("--days", type=int, default=SimConfig.days)
    sim.add_argument("--operations", type=int, default=SimConfig.n_operations)
    sim.add_argument("--seed", type=int, default=SimConfig.seed)

    base = sub.add_parser("baselines", help="train and evaluate B0/B1/B2 on an AMLworld-format CSV")
    base.add_argument("--raw", required=True, help="e.g. data/raw/HI-Small_Trans.csv")
    base.add_argument("--out", default="reports")
    base.add_argument("--cache", default="data/processed")

    gnn = sub.add_parser("gnn", help="train the causal temporal GNN and the hybrid GNN->LightGBM model")
    gnn.add_argument("--raw", required=True)
    gnn.add_argument("--out", default="reports")
    gnn.add_argument("--cache", default="data/processed", help="where `baselines` cached the features")
    gnn.add_argument("--epochs", type=int, default=8)
    gnn.add_argument("--seed", type=int, default=7)
    gnn.add_argument("--no-hybrid", action="store_true")

    bench = sub.add_parser("serve-bench", help="replay transactions through the real-time scorer, report latency")
    bench.add_argument("--raw", required=True)
    bench.add_argument("--models", default="reports")
    bench.add_argument("--name", default="B2_lgbm_graph")
    bench.add_argument("--limit", type=int, default=200_000)

    serve = sub.add_parser("serve", help="run the FastAPI scoring service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("worker", help="run the Kafka scoring worker (configured by environment variables)")

    rep = sub.add_parser("replay", help="replay a CSV into Kafka")
    rep.add_argument("--raw", required=True)
    rep.add_argument("--brokers", default="127.0.0.1:19092")
    rep.add_argument("--topic", default="txns")
    rep.add_argument("--rate", type=float, default=0.0, help="transactions per second; 0 = unthrottled")
    rep.add_argument("--limit", type=int, default=100_000)

    rg = sub.add_parser("rings", help="mine laundering rings from model scores and write investigator case files")
    rg.add_argument("--features", required=True, help="features parquet cached by `baselines`")
    rg.add_argument("--models", default="reports")
    rg.add_argument("--dataset", required=True, help="label used in output file names")
    rg.add_argument("--ops", default=None, help="ground-truth operations sidecar (simulator only)")
    rg.add_argument("--out", default="reports/rings")
    rg.add_argument("--top", type=int, default=300)

    con = sub.add_parser("console", help="serve the investigator console over a cases file")
    con.add_argument("--cases", default=None, help="case file from `ringbreaker rings` (optional with --live-brokers)")
    con.add_argument("--live-brokers", default=None, help="Kafka brokers: also show clusters of live alerts")
    con.add_argument("--live-topic", default="alerts")
    con.add_argument("--live-window-h", type=float, default=24.0, help="event-time window for grouping live alerts")
    con.add_argument("--live-from-start", action="store_true", help="read the alerts topic from the beginning")
    con.add_argument("--host", default="127.0.0.1")
    con.add_argument("--port", type=int, default=8001)

    ms = sub.add_parser("seeds", help="re-train B1/B2 (and ring tuning) for several seeds")
    ms.add_argument("--features", required=True)
    ms.add_argument("--out", default="reports/seeds/lgbm")
    ms.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13, 17, 19])

    ag = sub.add_parser("ci", help="seed spread + block-bootstrap confidence intervals from saved predictions")
    ag.add_argument("--features", required=True)
    ag.add_argument("--lgbm-dir", default="reports/seeds/lgbm")
    ag.add_argument("--gnn-dirs", nargs="+", default=["reports"] + [f"reports/seeds/s{s}" for s in (11, 13, 17, 19)])
    ag.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13, 17, 19])
    ag.add_argument("--out", default="reports/multiseed_HI-Small.json")
    ag.add_argument("--n-boot", type=int, default=1000)

    dr = sub.add_parser("drift", help="perturb the test stream and check the label-free drift monitor notices")
    dr.add_argument("--raw", required=True)
    dr.add_argument("--features", required=True)
    dr.add_argument("--model-dir", default="reports")
    dr.add_argument("--out", default="reports/drift_HI-Small.json")
    dr.add_argument("--onset-hours", type=int, default=0, help="hours after the first midnight of the test period when the shift begins")
    dr.add_argument("--scenarios", nargs="+", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "simulate":
        t0 = time.perf_counter()
        df = simulate(SimConfig(n_accounts=args.accounts, days=args.days, n_operations=args.operations, seed=args.seed))
        write_csv(df, args.out)
        print(f"wrote {len(df):,} transactions ({df['Is Laundering'].mean():.3%} laundering) "
              f"to {args.out} in {time.perf_counter() - t0:.1f}s")
    elif args.cmd == "baselines":
        report = run_baselines(args.raw, args.out, args.cache)
        from .baselines import to_markdown

        print(to_markdown(report))
    elif args.cmd == "serve-bench":

        from .scorer import benchmark

        print(json.dumps(benchmark(args.raw, args.models, args.name, args.limit), indent=2))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("ringbreaker.service:app", host=args.host, port=args.port, log_level="warning")
    elif args.cmd == "worker":
        from .worker import main as run_worker

        run_worker()
    elif args.cmd == "rings":
        from .ring_run import run

        print(json.dumps(run(args.features, args.models, args.out, args.dataset, args.ops, top=args.top), indent=2))
    elif args.cmd == "console":
        import uvicorn

        from .console import create_app
        from .live import LiveFeed

        feed = (LiveFeed(args.live_brokers, args.live_topic, args.live_window_h, from_start=args.live_from_start).start()
                if args.live_brokers else None)
        uvicorn.run(create_app(args.cases, feed), host=args.host, port=args.port)
    elif args.cmd == "seeds":
        from .multiseed import run_lgbm_seeds

        run_lgbm_seeds(args.features, args.out, args.seeds)
    elif args.cmd == "ci":
        from .multiseed import aggregate

        aggregate(args.features, args.lgbm_dir, args.gnn_dirs, args.seeds, args.out, args.n_boot)
        print(f"wrote {args.out}")
    elif args.cmd == "drift":
        from .drift import run_experiment

        run_experiment(args.raw, args.features, args.model_dir, args.out, onset_hours=args.onset_hours,
                       scenarios=args.scenarios)
        print(f"wrote {args.out}")
    elif args.cmd == "replay":

        from .replay import replay

        print(json.dumps(replay(args.raw, args.brokers, args.topic, args.rate, args.limit)))
    elif args.cmd == "gnn":
        from .gnn import TrainConfig
        from .gnn_run import run_gnn

        report = run_gnn(args.raw, args.out, args.cache, TrainConfig(epochs=args.epochs, seed=args.seed), hybrid=not args.no_hybrid)
        for name, r in report["results"].items():
            print(f"{name}: PR-AUC {r['pr_auc']:.3f}  minority F1 {r['f1']:.3f}  "
                  f"precision {r['precision']:.3f}  recall {r['recall']:.3f}")


if __name__ == "__main__":
    main()
