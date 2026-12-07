"""B0: a rules engine of the kind banks run before ML.

Thresholds are set from training-data percentiles (not tuned on labels), the way a compliance
team sets "top 1% of amounts" style limits. The score is the number of rules a transaction
trips; a small amount term breaks ties so the score can be ranked for PR-AUC.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def fit_rule_thresholds(train: pl.DataFrame) -> dict[str, float]:
    q = lambda col, p: float(train[col].quantile(p))  # noqa: E731
    return {
        "amount_p99": q("amount", 0.99),
        "amount_p90": q("amount", 0.90),
        "src_out_cnt_24h_p99": q("src_out_cnt_24h", 0.99),
        "dst_in_uniq_24h_p99": q("dst_in_uniq_24h", 0.99),
    }


def rule_hits(df: pl.DataFrame, t: dict[str, float]) -> pl.DataFrame:
    return df.select(
        large_amount=pl.col("amount") >= t["amount_p99"],
        high_velocity=pl.col("src_out_cnt_24h") >= t["src_out_cnt_24h_p99"],
        payee_fan_in=pl.col("dst_in_uniq_24h") >= t["dst_in_uniq_24h_p99"],
        pass_through=(pl.col("src_in_sum_24h") > 0) & pl.col("amount_vs_src_in_24h").is_between(0.8, 1.05),
        new_account_large=(pl.col("src_age_h") < 24) & (pl.col("amount") >= t["amount_p90"]),
        round_cash=(pl.col("is_round_100") == 1) & (pl.col("fmt").cast(pl.Utf8) == "Cash"),
    )


def rule_score(df: pl.DataFrame, t: dict[str, float]) -> np.ndarray:
    hits = rule_hits(df, t).with_columns(pl.all().cast(pl.Int32))
    n_hits = hits.sum_horizontal().to_numpy().astype(float)
    amount = df["amount"].to_numpy()
    tie_break = amount / (amount.max() + 1.0) * 0.5  # < 1, never outranks an extra rule hit
    return n_hits + tie_break
