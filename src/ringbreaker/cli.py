"""Command line: `ringbreaker simulate ...` and `ringbreaker baselines ...`."""

from __future__ import annotations

import argparse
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


if __name__ == "__main__":
    main()
