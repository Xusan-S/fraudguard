"""Signals of an unusual operation and explanations for the app (contract 5).

ONE list of signals, used in two places:
    - models/rules.py adds them up into a risk score (our hand-written baseline, no ML);
    - explain(history, txn) turns the strongest ones into short phrases for the user.
So an explanation always names the same things the rules looked at.

    reasons = explain(history, txn)   # e.g. ["5 operations in the last 10 minutes", "operation from a new device"]

What explain() does NOT do: it does not explain why the GRU or any other model gave its score.
It says what is unusual about this operation compared with the user's own past.

Each signal: strength 0..1 computed from the features (0 = normal, 1 = very unusual),
a weight (how much the rules trust it) and a phrase template. Weights were set by hand and
compared on VAL only (a few variants, the best val PR-AUC kept), never on test.
The strength functions work both on one operation (dict of numbers) and on a whole
DataFrame of features (pandas columns), so training and the app use the same code.
"""
import math

import numpy as np

from features.build import compute_features

MIN_CONTRIBUTION = 0.05  # weaker signals are not worth showing to the user
MAX_REASONS = 3


def _clip(x):
    return np.clip(x, 0.0, 1.0)


def _minutes(f):
    return math.expm1(f["log_minutes_since_prev"])


# name: (weight, strength(f), phrase(f))
SIGNALS = {
    "new_device": (
        0.60,
        lambda f: (f["device_age_days"] < 1) * (f["n_txn_30d"] > 0) * (1 - f["is_income"]),
        lambda f: "operation from a new device",
    ),
    "new_recipient": (
        0.25,
        lambda f: f["p2p_recipient_is_new"],
        lambda f: "transfer to a new recipient",
    ),
    "big_amount": (
        0.35,
        lambda f: _clip((f["amount_vs_median_30d"] - 3) / 7),
        lambda f: f"amount {f['amount_vs_median_30d']:.0f}x higher than usual",
    ),
    "big_share_of_balance": (
        0.40,
        lambda f: _clip((f["share_of_balance"] - 0.5) / 0.4),
        lambda f: f"{f['share_of_balance']:.0%} of the balance",
    ),
    "money_drained_24h": (
        0.45,
        lambda f: _clip((f["share_out_24h"] - 0.6) / 0.35) * (1 - f["is_income"]),
        lambda f: f"{min(f['share_out_24h'], 1):.0%} of the money sent out within 24 hours",
    ),
    "burst": (
        0.70,
        lambda f: _clip((f["n_txn_10min"] - 1) / 3),
        lambda f: f"{int(f['n_txn_10min']) + 1} operations within 10 minutes",
    ),
    "many_new_recipients": (
        0.40,
        lambda f: _clip((f["n_new_recipients_24h"] - 1) / 2),
        lambda f: f"{int(f['n_new_recipients_24h'])} new recipients in the last 24 hours",
    ),
    "impossible_travel": (
        0.40,
        lambda f: f["impossible_travel"],
        lambda f: f"{f['km_from_prev']:,.0f} km from the previous operation {_minutes(f):.0f} min ago",
    ),
    "server_or_vpn": (
        0.45,
        lambda f: np.maximum(f["net_datacenter"] * 1.0, f["net_vpn"] * (0.2 + 0.6 * f["network_is_new"])),
        lambda f: "connection through a server (datacenter IP)" if f["net_datacenter"] else
                  ("first operation through a VPN" if f["network_is_new"] else "connection through a VPN"),
    ),
    "new_country": (
        0.30,
        lambda f: f["country_is_new"] * f["is_foreign"],
        lambda f: "first operation from abroad",
    ),
    "fresh_income_sent_out": (
        0.45,
        lambda f: _clip((f["amount_vs_income_24h"] - 0.5) / 0.4),
        lambda f: ("sends all the money that came in the last 24 hours" if f["amount_vs_income_24h"] >= 1
                   else f"sends {f['amount_vs_income_24h']:.0%} of the money that came in the last 24 hours"),
    ),
    "unusual_night_hour": (
        0.20,
        lambda f: f["hour_is_unusual"] * f["is_night"],
        lambda f: f"unusual time for this client ({int(f['hour']):02d}:00)",
    ),
    "new_merchant": (
        0.10,
        lambda f: f["merchant_is_new"],
        lambda f: "first payment to this merchant",
    ),
}


def contributions(f):
    """weight x strength of every signal. f: dict of features or a DataFrame of features."""
    return {name: w * strength(f) for name, (w, strength, _) in SIGNALS.items()}


def explain_features(f, max_reasons=MAX_REASONS):
    """Phrases for one operation whose features are already computed (dict)."""
    if f["is_income"]:
        return []  # incoming money is not checked
    contrib = contributions(f)
    top = sorted((c, name) for name, c in contrib.items() if c >= MIN_CONTRIBUTION)[::-1]
    return [SIGNALS[name][2](f) for _, name in top[:max_reasons]]


def explain(history, txn, max_reasons=MAX_REASONS):
    """Contract 5: up to 3 strongest reasons why `txn` is unusual for this user.

    history: DataFrame of the user's earlier operations (transactions.parquet format).
    txn: dict with the columns of features.build.INPUT_COLUMNS.
    Returns [] when nothing stands out.
    """
    return explain_features(compute_features(history, txn), max_reasons)
