"""UPI-style payment simulator with labelled mule / laundering operations.

Writes the same CSV format as IBM AMLworld, so every downstream step runs unchanged on either.

Legitimate behaviour (including look-alikes that fool simple rules):
  * personal accounts paying contacts, merchants and strangers, mostly in daytime
  * merchants: heavy fan-in from many unrelated payers, then weekly payouts of most of the
    inflow to suppliers (legitimate pass-through)
  * payroll accounts: funded by a corporate account, then fan out salaries the next day
    (legitimate fan-out and pass-through)

Laundering operations (every transaction inside one is labelled 1):
  * scam_collection: many victims pay one collector mule within hours; the money is forwarded
    within minutes through a second mule layer to cash withdrawal or a crypto exchange
  * chain (stack/layering): a long sequence of fast hops with a small skim at each hop
  * scatter_gather: one source splits money across mules that each forward to one sink
  * cycle: money goes round a loop of accounts and returns to the start

Mules are either brand-new accounts (some with a little warm-up activity) or recruited real
accounts that keep their normal behaviour, so "account age" alone does not give them away.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

FMT_NORMAL = (["UPI", "IMPS", "NEFT", "Card"], [0.70, 0.15, 0.10, 0.05])
CCY = "Indian Rupee"


@dataclass
class SimConfig:
    n_accounts: int = 20_000
    n_banks: int = 30
    days: int = 30
    start: datetime = datetime(2026, 1, 1)
    mean_txn_per_day: float = 1.2
    merchant_frac: float = 0.02
    payroll_frac: float = 0.003
    n_operations: int = 120
    recruited_mule_frac: float = 0.3
    seed: int = 0


class _Sim:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        n = cfg.n_accounts
        self.bank = self.rng.integers(0, cfg.n_banks, size=n)
        kinds = self.rng.random(n)
        self.is_merchant = kinds < cfg.merchant_frac
        self.is_payroll = (kinds >= cfg.merchant_frac) & (kinds < cfg.merchant_frac + cfg.payroll_frac)
        self.personal = np.flatnonzero(~self.is_merchant & ~self.is_payroll)
        self.merchants = np.flatnonzero(self.is_merchant)
        self.payrolls = np.flatnonzero(self.is_payroll)
        self.next_id = n  # ids >= n are accounts created during the simulation (mules, sinks)
        self.extra_bank: dict[int, int] = {}
        self.rows: list[tuple[float, int, int, float, str, int]] = []  # (t_hours, src, dst, amt, fmt, label)
        self.horizon = cfg.days * 24.0
        self.cur_op: tuple[int, str] = (-1, "")  # (operation id, type) stamped on rows added now
        self.row_ops: list[tuple[int, str]] = []  # parallel to self.rows: ground truth for ring mining

    # ---------------------------------------------------------------- helpers
    def new_account(self) -> int:
        acct = self.next_id
        self.next_id += 1
        self.extra_bank[acct] = int(self.rng.integers(0, self.cfg.n_banks))
        return acct

    def add(self, t: float, src: int, dst: int, amt: float, fmt: str, label: int) -> None:
        if 0 <= t < self.horizon and src != dst and amt > 0:
            self.rows.append((t, src, dst, round(float(amt), 2), fmt, label))
            self.row_ops.append(self.cur_op)

    def _time_of_day(self, size: int) -> np.ndarray:
        """Hours in [0, 24): mostly daytime with a thin night tail."""
        day = self.rng.normal(14.0, 3.5, size=size)
        night = self.rng.uniform(0, 24, size=size)
        return np.clip(np.where(self.rng.random(size) < 0.9, day, night), 0, 23.99)

    # ---------------------------------------------------------------- legit traffic
    def personal_traffic(self) -> pl.DataFrame:
        cfg, rng = self.cfg, self.rng
        p = self.personal
        rate = rng.lognormal(np.log(cfg.mean_txn_per_day), 0.8, size=len(p))
        counts = rng.poisson(rate * cfg.days)
        src = np.repeat(p, counts)
        m = len(src)
        contacts = rng.choice(p, size=(cfg.n_accounts, 10))
        mzipf = 1.0 / np.arange(1, len(self.merchants) + 1) ** 1.1
        mzipf /= mzipf.sum()
        u = rng.random(m)
        dst = np.where(
            u < 0.55,
            contacts[src, rng.integers(0, 10, size=m)],
            np.where(u < 0.9, rng.choice(self.merchants, size=m, p=mzipf), rng.choice(p, size=m)),
        )
        scale = rng.normal(np.log(800), 0.8, size=cfg.n_accounts)
        amt = rng.lognormal(scale[src], 0.9)
        amt = np.where(np.isin(dst, self.merchants), amt * 0.6, amt)
        t = rng.integers(0, cfg.days, size=m) * 24.0 + self._time_of_day(m)
        fmt = rng.choice(FMT_NORMAL[0], size=m, p=FMT_NORMAL[1])
        return pl.DataFrame(
            {"t": t, "src": src, "dst": dst, "amt": np.round(amt, 2), "fmt": fmt, "label": np.zeros(m, np.int8)}
        )

    def merchant_payouts(self, personal: pl.DataFrame) -> None:
        """Each week a merchant pays most of that week's inflow to 1-3 suppliers (legit pass-through)."""
        weekly = (
            personal.filter(pl.col("dst").is_in(self.merchants.tolist()))
            .with_columns(week=(pl.col("t") // (24 * 7)).cast(pl.Int64))
            .group_by("dst", "week")
            .agg(pl.col("amt").sum().alias("inflow"))
        )
        suppliers = self.rng.choice(self.personal, size=(self.cfg.n_accounts, 3))
        for merchant, week, inflow in weekly.iter_rows():
            k = int(self.rng.integers(1, 4))
            share = self.rng.dirichlet(np.ones(k)) * inflow * self.rng.uniform(0.7, 0.95)
            t0 = (week + 1) * 24 * 7 + self.rng.uniform(9, 18)
            for j in range(k):
                self.add(t0 + j * 0.05, merchant, int(suppliers[merchant, j]), share[j], "NEFT", 0)

    def payroll_runs(self) -> None:
        """Corporate funds the payroll account, which fans out salaries the next day."""
        for acct in self.payrolls:
            staff = self.rng.choice(self.personal, size=int(self.rng.integers(20, 80)), replace=False)
            salary = self.rng.lognormal(np.log(30_000), 0.5, size=len(staff))
            corporate = int(self.rng.choice(self.personal))
            for pay_day in range(int(self.rng.integers(0, 14)), self.cfg.days, 14):
                total = salary.sum() * self.rng.uniform(1.0, 1.05)
                self.add(pay_day * 24 - 6 + self.rng.uniform(0, 2), corporate, int(acct), total, "NEFT", 0)
                t = pay_day * 24 + 10 + self.rng.uniform(0, 1)
                for s, amt in zip(staff, salary):
                    self.add(t + self.rng.uniform(0, 0.5), int(acct), int(s), amt, "NEFT", 0)

    # ---------------------------------------------------------------- mules
    def mule(self) -> int:
        if self.rng.random() < self.cfg.recruited_mule_frac:
            return int(self.rng.choice(self.personal))  # recruited real account, keeps normal activity
        acct = self.new_account()
        if self.rng.random() < 0.4:  # warm-up activity so the account does not look brand new
            for _ in range(int(self.rng.integers(1, 4))):
                self.add(self.rng.uniform(0, self.horizon * 0.3), int(self.rng.choice(self.personal)), acct,
                         self.rng.lognormal(np.log(500), 0.5), "UPI", 0)
        return acct

    def cash_out(self, t: float, src: int, amt: float) -> None:
        """Withdraw as cash, or send to a crypto exchange's collection account."""
        if self.rng.random() < 0.6:
            sink = self.new_account()
            self.add(t, src, sink, amt, "Cash", 1)
        else:
            self.add(t, src, self.exchange, amt, "IMPS", 1)

    def _amount(self, mu: float, sigma: float = 0.6) -> float:
        a = self.rng.lognormal(np.log(mu), sigma)
        return round(a, -2) if self.rng.random() < 0.5 else a  # scammers like round numbers

    def scam_collection(self, t0: float) -> None:
        collector = self.mule()
        victims = self.rng.choice(self.personal, size=int(self.rng.integers(5, 25)), replace=False)
        window = self.rng.uniform(1, 12)
        t_last, total = t0, 0.0
        for v in victims:
            t = t0 + self.rng.uniform(0, window)
            amt = self._amount(5_000, 0.7)
            self.add(t, int(v), collector, amt, "UPI", 1)
            t_last, total = max(t_last, t), total + amt
        layer2 = [self.mule() for _ in range(int(self.rng.integers(1, 4)))]
        t = t_last + self.rng.uniform(0.15, 2)
        out = total * self.rng.uniform(0.9, 0.98)
        for m2, share in zip(layer2, self.rng.dirichlet(np.ones(len(layer2))) * out):
            self.add(t, collector, m2, share, "IMPS", 1)
            self.cash_out(t + self.rng.uniform(0.1, 3), m2, share * self.rng.uniform(0.92, 0.99))

    def chain(self, t0: float) -> None:
        hops = [self.mule() for _ in range(int(self.rng.integers(3, 7)))]
        src, amt, t = self.new_account(), self._amount(150_000, 0.8), t0
        for h in hops:
            self.add(t, src, h, amt, str(self.rng.choice(["IMPS", "NEFT", "UPI"])), 1)
            src, amt, t = h, amt * self.rng.uniform(0.95, 0.995), t + self.rng.uniform(0.15, 4)
        self.cash_out(t, src, amt)

    def scatter_gather(self, t0: float) -> None:
        source, sink = self.mule(), self.mule()
        mids = [self.mule() for _ in range(int(self.rng.integers(3, 9)))]
        total = self._amount(200_000, 0.7)
        for m, share in zip(mids, self.rng.dirichlet(np.ones(len(mids))) * total):
            t = t0 + self.rng.uniform(0, 1)
            self.add(t, source, m, share, "IMPS", 1)
            self.add(t + self.rng.uniform(1, 24), m, sink, share * self.rng.uniform(0.95, 0.99), "IMPS", 1)

    def cycle(self, t0: float) -> None:
        loop = [self.mule() for _ in range(int(self.rng.integers(3, 6)))]
        amt, t = self._amount(80_000, 0.6), t0
        for a, b in zip(loop, loop[1:] + loop[:1]):
            self.add(t, a, b, amt, "NEFT", 1)
            amt, t = amt * self.rng.uniform(0.97, 1.0), t + self.rng.uniform(1, 12)

    def laundering(self) -> None:
        self.exchange = self.new_account()
        ops = [self.scam_collection, self.chain, self.scatter_gather, self.cycle]
        weights = [0.45, 0.2, 0.2, 0.15]
        for k in range(self.cfg.n_operations):
            op = ops[self.rng.choice(len(ops), p=weights)]
            self.cur_op = (k, op.__name__)
            op(self.rng.uniform(0, self.horizon - 48))
        self.cur_op = (-1, "")

    # ---------------------------------------------------------------- output
    def run(self) -> pl.DataFrame:
        personal = self.personal_traffic()
        self.merchant_payouts(personal)
        self.payroll_runs()
        self.laundering()
        extra = pl.DataFrame(
            self.rows, schema=["t", "src", "dst", "amt", "fmt", "label"], orient="row"
        ).with_columns(pl.col("label").cast(pl.Int8),
                       op_id=pl.Series([o[0] for o in self.row_ops], dtype=pl.Int64),
                       op_type=pl.Series([o[1] for o in self.row_ops], dtype=pl.Utf8))
        extra = extra.with_columns(pl.col("src", "dst").cast(pl.Int64))
        df = pl.concat([personal.with_columns(op_id=pl.lit(-1, dtype=pl.Int64), op_type=pl.lit("")), extra],
                       how="vertical_relaxed")
        return self._to_aml_format(df.filter((pl.col("t") < self.horizon) & (pl.col("src") != pl.col("dst"))))

    def _to_aml_format(self, df: pl.DataFrame) -> pl.DataFrame:
        bank_of = np.concatenate([self.bank, np.zeros(max(self.next_id - self.cfg.n_accounts, 0), np.int64)])
        for acct, b in self.extra_bank.items():
            bank_of[acct] = b
        src = df["src"].to_numpy()
        dst = df["dst"].to_numpy()
        minutes = np.floor(df["t"].to_numpy() * 60).astype("int64")
        ts = (np.datetime64(self.cfg.start, "m") + minutes.astype("timedelta64[m]")).astype("datetime64[us]")
        out = pl.DataFrame(
            {
                "Timestamp": pl.Series(ts).dt.strftime("%Y/%m/%d %H:%M"),
                "From Bank": [f"{b:03d}" for b in bank_of[src]],
                "From Account": [f"{a:09X}" for a in src],
                "To Bank": [f"{b:03d}" for b in bank_of[dst]],
                "To Account": [f"{a:09X}" for a in dst],
                "Amount Received": df["amt"],
                "Receiving Currency": CCY,
                "Amount Paid": df["amt"],
                "Payment Currency": CCY,
                "Payment Format": df["fmt"],
                "Is Laundering": df["label"],
                "_op_id": df["op_id"],
                "_op_type": df["op_type"],
            }
        )
        return out.sort("Timestamp", maintain_order=True)


def simulate(cfg: SimConfig | None = None) -> pl.DataFrame:
    """Return a simulated AMLworld-format table (header names as in the AMLworld CSVs)."""
    return _Sim(cfg or SimConfig()).run()


def write_csv(df: pl.DataFrame, path: str | Path) -> None:
    """Write with AMLworld's exact header, which repeats 'Account' twice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "_op_id" in df.columns:
        # Ground truth sidecar: txn_id is the row index, which equals `load_transactions`' txn_id
        # (the table is already in stable time order). Not part of the AMLworld format.
        ops = df.with_row_index("txn_id").filter(pl.col("_op_id") >= 0).select(
            "txn_id", op_id="_op_id", op_type="_op_type")
        ops.write_csv(path.with_suffix(".ops.csv"))
        df = df.drop("_op_id", "_op_type")
    header = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
    with path.open("w") as f:
        f.write(header)
        df.write_csv(f, include_header=False)

