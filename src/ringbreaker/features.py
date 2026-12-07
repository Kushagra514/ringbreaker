"""Point-in-time feature engineering.

Every feature of transaction t is computed only from transactions with a timestamp strictly
earlier than t's (closed="left" windows). That is what a live scorer could know at decision
time, so there is no future leakage, and the same definitions can later be ported to the
streaming engine and checked for training/serving parity.

Each transaction is viewed from both ends as an "account event":
    role = out  -> the event in the payer's (src) history
    role = in   -> the event in the payee's (dst) history
Windows over each account's combined event stream give, at the moment of a
transaction, how much that account has recently sent and received, and to/from how many
distinct counterparties.

Feature groups
--------------
TXN    the transaction itself (amount, format, hour, round amount, same bank, ...)
B1     "own-role" velocity: what the payer has been sending, what the payee has been receiving
GRAPH  relational features: the payer's recent *inflows* (pass-through / mule signal), the
       payee's recent *outflows*, fan-in/fan-out counts, pair history, reciprocal edges,
       account age
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

WINDOWS = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "7d": timedelta(days=7)}
UNIQ_WINDOWS = ("24h", "7d")
ROLES = {"out": 0, "in": 1}


def _account_events(txns: pl.DataFrame) -> pl.DataFrame:
    out_ev = txns.select(
        "txn_id", "ts", pl.col("src").alias("account"), pl.col("dst").alias("cpty"), "amount",
        pl.lit(0, pl.Int8).alias("is_in"),
    )
    in_ev = txns.select(
        "txn_id", "ts", pl.col("dst").alias("account"), pl.col("src").alias("cpty"), "amount",
        pl.lit(1, pl.Int8).alias("is_in"),
    )
    return pl.concat([out_ev, in_ev]).sort("account", "ts", "txn_id").with_row_index("eid")


# ---------------------------------------------------------------------------------------------
# Window aggregates in O(n log n) time and O(n) memory.
#
# A naive rolling window materialises every window, which explodes for busy accounts (a
# merchant with 50k payments a week). Instead we use prefix sums:
#     sum over [t - W, t)  =  S(< t) - S(< t - W)
# where S(< q) is the account's cumulative total over events strictly before time q, looked up
# with an as-of join. Ties at the same timestamp are therefore excluded, exactly as in a live
# system that has not yet seen other events of the same minute.
# ---------------------------------------------------------------------------------------------


def to_cents(expr: pl.Expr) -> pl.Expr:
    """Amount in hundredths as an exact int64 (the representation all window sums use)."""
    return (expr * 100).round(0).cast(pl.Int64)


def _prefix_before(points: pl.DataFrame, queries: pl.DataFrame, value_cols: list[str]) -> pl.DataFrame:
    """For each query (eid, account, q), the sum of each value column over points of the same
    account with x < q. `points` has columns account, x, *value_cols."""
    cum = (
        points.group_by("account", "x").agg(pl.col(value_cols).sum())
        .sort("account", "x")
        .with_columns(pl.col(value_cols).cum_sum().over("account"))
        .sort("x")
    )
    joined = queries.sort("q").join_asof(
        cum, left_on="q", right_on="x", by="account", strategy="backward",
        allow_exact_matches=False, check_sortedness=False,
    )
    return joined.select("eid", *[pl.col(c).fill_null(0) for c in value_cols]).sort("eid")


def _window_sums(ev: pl.DataFrame, role: str, window: timedelta) -> pl.DataFrame:
    # Sums are accumulated as exact integers in hundredths (paise/cents): float prefix sums
    # S(<t) - S(<t-W) lose precision as totals grow, and the online engine's running totals
    # drift differently, so float sums can never match exactly. Integers always do.
    pts = ev.filter(pl.col("is_in") == ROLES[role]).select(
        "account", pl.col("ts").alias("x"), pl.lit(1, pl.Int64).alias("cnt"), to_cents(pl.col("amount")).alias("sum")
    )
    now = _prefix_before(pts, ev.select("eid", "account", pl.col("ts").alias("q")), ["cnt", "sum"])
    then = _prefix_before(pts, ev.select("eid", "account", (pl.col("ts") - window).alias("q")), ["cnt", "sum"])
    return pl.DataFrame({"cnt": now["cnt"] - then["cnt"], "sum": (now["sum"] - then["sum"]) / 100.0})


def _window_distinct(ev: pl.DataFrame, role: str, window: timedelta) -> pl.Series:
    """Exact number of distinct counterparties in [t - W, t), in linear memory.

    Counterparty c is counted at query time t iff its first occurrence e inside the window has
    no earlier occurrence p in the window, i.e. te in [t-W, t) and p < t-W. Rearranged, event e
    contributes to exactly the queries with  a_e < t <= b_e  where
        a_e = max(te, p_e + W)   (p_e = previous occurrence of the same counterparty)
        b_e = te + W
    so the count is  #{a_e < t} - #{b_e < t}, two prefix counts.
    """
    sub = (
        ev.filter(pl.col("is_in") == ROLES[role])
        .sort("account", "cpty", "ts")
        .with_columns(prev=pl.col("ts").shift(1).over("account", "cpty"))
    )
    a = sub.select("account", pl.max_horizontal("ts", pl.col("prev") + window).alias("x"), pl.lit(1, pl.Int64).alias("n"))
    b = sub.select("account", (pl.col("ts") + window).alias("x"), pl.lit(1, pl.Int64).alias("n"))
    q = ev.select("eid", "account", pl.col("ts").alias("q"))
    return (_prefix_before(a, q, ["n"])["n"] - _prefix_before(b, q, ["n"])["n"])


def account_window_features(txns: pl.DataFrame) -> pl.DataFrame:
    """Per (txn_id, is_in) window aggregates of the account on that side of the transaction."""
    ev = _account_events(txns)
    cols = {}
    for name, window in WINDOWS.items():
        for role in ROLES:
            sums = _window_sums(ev, role, window)
            # downcast as we go: 16 window columns x 2 events per transaction add up fast
            cols[f"{role}_cnt_{name}"] = sums["cnt"].cast(pl.Int32)
            # sums stay float64 until derived ratios are computed (see build_features)
            cols[f"{role}_sum_{name}"] = sums["sum"]
            if name in UNIQ_WINDOWS:
                cols[f"{role}_uniq_{name}"] = _window_distinct(ev, role, window).cast(pl.Int32)
    feats = ev.select("txn_id", "account", "is_in", "ts").with_columns(**cols)
    first_seen = ev.group_by("account").agg(pl.col("ts").min().alias("first_seen"))
    feats = feats.join(first_seen, on="account", how="left").with_columns(
        age_h=((pl.col("ts") - pl.col("first_seen")).dt.total_minutes() / 60.0).cast(pl.Float32)
    )
    return feats.drop("first_seen", "ts", "account")


def _pair_features(txns: pl.DataFrame) -> pl.DataFrame:
    ordered = txns.select("txn_id", "ts", "src", "dst").sort("ts", "txn_id")
    # how many earlier payments went src -> dst (ties at the same minute are excluded)
    pair_cnt = ordered.with_columns(
        pair_prior_cnt=(pl.col("ts").rank("min").over("src", "dst") - 1).cast(pl.Int32)
    ).select("txn_id", "pair_prior_cnt")
    # most recent earlier payment in the reverse direction (dst -> src): a 2-cycle signal
    reverse = ordered.select(
        pl.col("dst").alias("src"), pl.col("src").alias("dst"), pl.col("ts").alias("rev_ts")
    ).sort("rev_ts")
    rev = (
        ordered.sort("ts")
        .join_asof(reverse, left_on="ts", right_on="rev_ts", by=["src", "dst"], strategy="backward",
                   allow_exact_matches=False, check_sortedness=False)
        .with_columns(
            has_reverse=pl.col("rev_ts").is_not_null().cast(pl.Int8),
            hours_since_reverse=((pl.col("ts") - pl.col("rev_ts")).dt.total_minutes() / 60.0).cast(pl.Float32),
        )
        .select("txn_id", "has_reverse", "hours_since_reverse")
    )
    return pair_cnt.join(rev, on="txn_id")


def build_features(txns: pl.DataFrame) -> pl.DataFrame:
    """Return one row per transaction: ids, label, and all feature columns."""
    pair = _pair_features(txns)
    acc = account_window_features(txns)
    src_f = acc.filter(pl.col("is_in") == 0).drop("is_in")
    dst_f = acc.filter(pl.col("is_in") == 1).drop("is_in")
    src_f = src_f.rename({c: f"src_{c}" for c in src_f.columns if c != "txn_id"})
    dst_f = dst_f.rename({c: f"dst_{c}" for c in dst_f.columns if c != "txn_id"})

    base = txns.with_columns(
        log_amount=pl.col("amount").log1p(),
        is_round_100=((pl.col("amount_raw") % 100) == 0).cast(pl.Int8),
        hour=pl.col("ts").dt.hour().cast(pl.Int8),
        weekday=pl.col("ts").dt.weekday().cast(pl.Int8),
        same_bank=(pl.col("src_bank") == pl.col("dst_bank")).cast(pl.Int8),
        cross_ccy=(pl.col("pay_ccy") != pl.col("recv_ccy")).cast(pl.Int8),
        fmt=pl.col("fmt").cast(pl.Categorical),
    ).drop("src_bank", "dst_bank", "pay_ccy", "recv_ccy")
    df = base.join(src_f, on="txn_id").join(dst_f, on="txn_id").join(pair, on="txn_id")
    del acc, src_f, dst_f, pair
    eps = 1.0
    df = df.with_columns(
        # Mule signal: money leaving the payer relative to what just came in.
        src_passthrough_24h=(pl.col("src_out_sum_24h") + pl.col("amount")) / (pl.col("src_in_sum_24h") + eps),
        src_passthrough_1h=(pl.col("src_out_sum_1h") + pl.col("amount")) / (pl.col("src_in_sum_1h") + eps),
        amount_vs_src_in_24h=pl.col("amount") / (pl.col("src_in_sum_24h") + eps),
        amount_vs_src_avg_out_7d=pl.col("amount")
        / (pl.col("src_out_sum_7d") / pl.col("src_out_cnt_7d").cast(pl.Float64).clip(lower_bound=1) + eps),
    ).with_columns(
        # Downcast only now: computing ratios from already-rounded float32 sums gives different
        # values than the online engine (full precision, then one cast), which flips tree splits.
        # tests/test_scorer.py caught exactly that skew.
        pl.col(pl.Float64).exclude("amount", "amount_raw").cast(pl.Float32)
    ).sort("txn_id")
    return df


TXN_FEATURES = ["log_amount", "is_round_100", "hour", "weekday", "same_bank", "cross_ccy", "fmt"]


def _cols(prefix: str, direction: str) -> list[str]:
    cols = []
    for w in WINDOWS:
        cols += [f"{prefix}_{direction}_cnt_{w}", f"{prefix}_{direction}_sum_{w}"]
    cols += [f"{prefix}_{direction}_uniq_{w}" for w in UNIQ_WINDOWS]
    return cols


# B1: payer's outgoing velocity + payee's incoming velocity (single-entity, own-role history).
B1_FEATURES = TXN_FEATURES + _cols("src", "out") + _cols("dst", "in") + ["amount_vs_src_avg_out_7d"]

# B2 adds cross-role and relational structure: inflow-then-outflow, fan-in/out, pairs, cycles, age.
GRAPH_FEATURES = (
    _cols("src", "in")
    + _cols("dst", "out")
    + [
        "src_passthrough_24h", "src_passthrough_1h", "amount_vs_src_in_24h",
        "pair_prior_cnt", "has_reverse", "hours_since_reverse", "src_age_h", "dst_age_h",
    ]
)
B2_FEATURES = B1_FEATURES + GRAPH_FEATURES
