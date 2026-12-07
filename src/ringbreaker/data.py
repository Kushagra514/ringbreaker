"""Load AMLworld-format transaction CSVs into a canonical table and split them by time.

The IBM AMLworld files (HI-Small_Trans.csv etc.) and our own simulator share this header:

    Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
    Amount Paid, Payment Currency, Payment Format, Is Laundering

Canonical columns produced by :func:`load_transactions`:

    txn_id      int64     row order after a stable sort by time (the event order of the stream)
    ts          datetime  transaction time (minute resolution in AMLworld)
    src, dst    int64     dense account ids; an account is "<bank>_<account>" (numbers repeat across banks)
    amount      float64   amount paid, converted to the reference currency (see below)
    amount_raw  float64   amount paid in the payment currency
    pay_ccy, recv_ccy     str
    fmt         str       payment format (Wire, ACH, Cash, UPI, ...)
    label       int8      1 = laundering
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

AML_COLUMNS = [
    "Timestamp",
    "From Bank",
    "From Account",
    "To Bank",
    "To Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]


def read_raw_csv(path: str | Path) -> pl.DataFrame:
    """Read an AMLworld-format CSV. The two duplicate 'Account' headers are renamed."""
    df = pl.read_csv(
        path,
        has_header=True,
        new_columns=AML_COLUMNS,
        schema_overrides={
            "From Bank": pl.Utf8,
            "From Account": pl.Utf8,
            "To Bank": pl.Utf8,
            "To Account": pl.Utf8,
            "Amount Received": pl.Float64,
            "Amount Paid": pl.Float64,
            "Is Laundering": pl.Int8,
        },
    )
    return df


def currency_rates(raw: pl.DataFrame) -> dict[str, float]:
    """Estimate each currency's value in the reference (most common) currency.

    Cross-currency rows give implied rates: received/paid. We take the median implied rate for
    each (paid -> reference) pair. Currencies with no direct pair to the reference fall back
    to 1.0, which is only correct when the data is single-currency (like our simulator).
    """
    ref = raw.group_by("Payment Currency").len().sort("len", descending=True)["Payment Currency"][0]
    pairs = (
        raw.filter(
            (pl.col("Receiving Currency") == ref)
            & (pl.col("Payment Currency") != ref)
            & (pl.col("Amount Paid") > 0)
        )
        .group_by("Payment Currency")
        .agg((pl.col("Amount Received") / pl.col("Amount Paid")).median().alias("rate"))
    )
    rates = {ref: 1.0}
    rates.update(dict(zip(pairs["Payment Currency"], pairs["rate"])))
    for ccy in raw["Payment Currency"].unique().to_list():
        rates.setdefault(ccy, 1.0)
    return rates


def load_transactions(path: str | Path) -> pl.DataFrame:
    """Read a raw CSV and return the canonical, time-ordered transaction table."""
    raw = read_raw_csv(path)
    rates = currency_rates(raw)
    df = (
        raw.with_columns(
            ts=pl.col("Timestamp").str.to_datetime("%Y/%m/%d %H:%M"),
            src=pl.col("From Bank") + "_" + pl.col("From Account"),
            dst=pl.col("To Bank") + "_" + pl.col("To Account"),
            amount_raw=pl.col("Amount Paid"),
            amount=pl.col("Amount Paid")
            * pl.col("Payment Currency").replace_strict(rates, return_dtype=pl.Float64),
            pay_ccy=pl.col("Payment Currency"),
            recv_ccy=pl.col("Receiving Currency"),
            src_bank=pl.col("From Bank"),
            dst_bank=pl.col("To Bank"),
            fmt=pl.col("Payment Format"),
            label=pl.col("Is Laundering").cast(pl.Int8),
        )
        .select(
            "ts", "src", "dst", "src_bank", "dst_bank", "amount", "amount_raw",
            "pay_ccy", "recv_ccy", "fmt", "label",
        )
        # Stable sort: ties keep file order, so the stream order is deterministic.
        .sort("ts", maintain_order=True)
        .with_row_index("txn_id")
        .with_columns(pl.col("txn_id").cast(pl.Int64))
    )
    return encode_accounts(df)


def encode_accounts(df: pl.DataFrame) -> pl.DataFrame:
    """Replace "<bank>_<account>" string keys with dense Int64 ids (order of first appearance).

    Integer keys make every join and group-by in feature building several times cheaper in
    memory.
    """
    keys = pl.concat([df["src"], df["dst"]]).unique(maintain_order=True)
    mapping = pl.DataFrame({"key": keys, "id": pl.int_range(0, len(keys), eager=True, dtype=pl.Int64)})
    return df.with_columns(
        src=pl.col("src").replace_strict(mapping["key"], mapping["id"], return_dtype=pl.Int64),
        dst=pl.col("dst").replace_strict(mapping["key"], mapping["id"], return_dtype=pl.Int64),
    )


@dataclass(frozen=True)
class TimeSplit:
    train_end: object  # first timestamp NOT in train
    val_end: object  # first timestamp NOT in val


def temporal_split(df: pl.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> TimeSplit:
    """Split by time at transaction-count quantiles (60/20/20 by default).

    Cut points are timestamps, so all transactions sharing a timestamp land in the same split.
    Features are computed over the whole stream with point-in-time windows, so validation and
    test rows may use history from earlier splits (as a live system would) but never the future.
    """
    ts = df["ts"].sort()
    n = len(ts)
    train_end = ts[int(n * train_frac)]
    val_end = ts[int(n * (train_frac + val_frac))]
    return TimeSplit(train_end=train_end, val_end=val_end)


def assign_split(df: pl.DataFrame, split: TimeSplit) -> pl.DataFrame:
    return df.with_columns(
        split=pl.when(pl.col("ts") < split.train_end)
        .then(pl.lit("train"))
        .when(pl.col("ts") < split.val_end)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
    )
