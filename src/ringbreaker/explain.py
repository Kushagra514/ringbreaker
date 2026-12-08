"""Per-transaction explanations: exact TreeSHAP contributions turned into investigator-readable reasons.

LightGBM computes TreeSHAP natively (`pred_contrib=True`), so there is no extra dependency. The
contributions are in log-odds and sum, with a bias term, to the model's raw score, so a reason's
size is directly comparable to the others on the same transaction.
"""

from __future__ import annotations

import numpy as np

_WIN = {"1h": "the last hour", "24h": "the last 24 hours", "7d": "the last 7 days"}
_WHO = {"src": "Sender", "dst": "Receiver"}


def _inr(v: float) -> str:
    return f"{v:,.0f}"


def describe(name: str, value: float | None, vocab: list[str] | None = None) -> str:
    """One readable clause for a feature and its value on this transaction."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{name}: not available"
    v = float(value)
    parts = name.split("_")
    if name == "fmt":
        i = int(v)
        return f"Payment format is {vocab[i] if vocab and i < len(vocab) else 'unknown'}"
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fixed = {  # lambdas: only the matching entry is evaluated
        "log_amount": lambda: f"Amount is about {np.expm1(v):,.0f}",
        "is_round_100": lambda: "Amount is a round multiple of 100" if v else "Amount is not round",
        "hour": lambda: f"Sent at {int(v):02d}:00",
        "weekday": lambda: "Sent on a " + days[(int(v) - 1) % 7],
        "same_bank": lambda: "Same bank on both sides" if v else "Different banks",
        "cross_ccy": lambda: "Currency conversion involved" if v else "Single currency",
        "pair_prior_cnt": lambda: f"These two accounts had {int(v)} earlier payments",
        "has_reverse": lambda: "Receiver has paid the sender before" if v else "No payment in the reverse direction before",
        "hours_since_reverse": lambda: f"Receiver last paid the sender {v:,.1f}h earlier",
    }
    if name in fixed:
        return fixed[name]()
    if len(parts) >= 3 and parts[0] in _WHO and parts[1] == "passthrough":
        return f"Sender has moved out {v:,.1f}x what it received in {_WIN[parts[2]]}"
    if name.startswith("amount_vs_src_in"):
        return f"Amount is {v:,.1f}x what the sender received in the last 24 hours"
    if name == "amount_vs_src_avg_out_7d":
        return f"Amount is {v:,.1f}x the sender's average payment over 7 days"
    if len(parts) == 3 and parts[0] in _WHO and parts[2] == "h" and parts[1] == "age":
        return f"{_WHO[parts[0]]} account first seen {v:,.1f}h ago"
    if len(parts) == 4 and parts[0] in _WHO and parts[1] in ("out", "in") and parts[3] in _WIN:
        who, direction, stat, w = _WHO[parts[0]], parts[1], parts[2], _WIN[parts[3]]
        verb = "sent" if direction == "out" else "received"
        if stat == "cnt":
            return f"{who} {verb} {int(v)} payments in {w}"
        if stat == "sum":
            return f"{who} {verb} {_inr(v)} in total in {w}"
        if stat == "uniq":
            side = "different recipients" if direction == "out" else "different payers"
            return f"{who} {verb} {'to' if direction == 'out' else 'from'} {int(v)} {side} in {w}"
    return f"{name} = {v:,.3g}"


def contributions(booster, X: np.ndarray) -> np.ndarray:
    """TreeSHAP values, shape (n, n_features + 1); the last column is the bias."""
    c = booster.predict(X, pred_contrib=True, num_threads=4)
    return np.asarray(c)


def top_reasons(contrib_row: np.ndarray, x_row: np.ndarray, names: list[str], vocab: list[str] | None,
                k: int = 4) -> list[dict]:
    """The k features that pushed this transaction's score up the most (positive log-odds)."""
    order = np.argsort(-contrib_row[:-1])[:k]
    return [{"feature": names[i], "text": describe(names[i], float(x_row[i]), vocab),
             "contribution": round(float(contrib_row[i]), 3)} for i in order if contrib_row[i] > 0]
