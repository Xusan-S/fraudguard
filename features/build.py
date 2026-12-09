"""Features of one operation: what it is and how different it is from the user's habits.

ONE code path for training and for the app:
    - training:  build_features(transactions)      -> one row of features per operation
    - the app:   compute_features(history, txn)    -> features of one new operation

Both go through UserState: the user's past is replayed operation by operation, and the
features of an operation are computed BEFORE that operation is added to the state.
So a feature can only see operations strictly earlier than the current one.

    python -m features.build --version v2    # writes data/v2/features.parquet
"""
import argparse
import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from simulator.generate import LABEL_COLUMNS
from simulator.geo import NETWORKS, country, distance_km

HOUR = 3600
DAY = 24 * HOUR
NIGHT_HOURS = range(0, 6)
CATEGORIES = ["cafe", "taxi", "online_shop", "groceries", "utilities", "pharmacy",
              "wholesale", "restaurant", "hotel", "electronics", "games"]  # card payment categories
TXN_TYPES = ["card_payment", "p2p_transfer", "cash_withdrawal", "income"]
MIN_HISTORY_FOR_HOURS = 10  # fewer past operations: we do not know the user's usual hours yet
IMPOSSIBLE_SPEED_KMH = 900  # faster than a plane

FEATURE_COLUMNS = (
    ["log_amount"] + [f"is_{t}" for t in TXN_TYPES] + [f"cat_{c}" for c in CATEGORIES]
    + ["hour", "day_of_week", "is_night"]
    + ["p2p_recipient_is_new", "merchant_is_new", "device_is_new", "city_is_new"]
    + [f"net_{n}" for n in NETWORKS] + ["network_is_new", "is_foreign", "country_is_new"]
    + ["km_from_prev", "log_speed_kmh", "impossible_travel"]
    + ["amount_vs_median_30d", "share_of_balance", "hour_usual_share", "hour_is_unusual"]
    + ["n_txn_10min", "n_txn_1h", "log_sum_1h", "n_txn_24h", "log_sum_24h", "share_out_24h",
       "log_minutes_since_prev", "n_new_recipients_24h", "device_age_days", "n_txn_30d",
       "log_income_1h", "log_income_24h", "amount_vs_income_24h"]
)


def to_seconds(ts):
    """Timestamp -> seconds since 1970. Works for pd.Timestamp, datetime and strings."""
    return pd.Timestamp(ts).timestamp()


class UserState:
    """Everything we remember about one user's past operations."""

    def __init__(self):
        self.recipients = set()      # p2p recipients ever paid
        self.merchants = set()       # merchants ever paid
        self.devices = {}            # device -> time first seen
        self.cities = set()
        self.countries = set()
        self.networks = set()        # networks used for app operations ("none" = terminal, not counted)
        self.incomes = deque()       # incoming money of the last 24 h: (t, amount)
        self.last_out_t = None       # time and city of the last outgoing operation (for travel speed)
        self.last_out_city = None
        self.recent = deque()        # outgoing operations of the last 30 days: (t, amount, hour, new_recipient)
        self.hour_counts = np.zeros(24, dtype=int)  # hours of the operations in `recent`
        self.last_t = None
        self.last_balance = None
        self.n_outgoing = 0          # outgoing operations ever

    def _forget_older_than(self, t):
        while self.recent and self.recent[0][0] < t - 30 * DAY:
            self.hour_counts[self.recent.popleft()[2]] -= 1

    def features(self, op):
        """Features of `op` from the past only. `op` is a dict with the transaction columns."""
        t = to_seconds(op["timestamp"])
        self._forget_older_than(t)
        ts = pd.Timestamp(op["timestamp"])
        amount = float(op["amount"])
        txn_type = op["txn_type"]
        outgoing = txn_type != "income"
        has_past = self.n_outgoing > 0

        f = {"log_amount": math.log1p(amount)}
        for name in TXN_TYPES:
            f[f"is_{name}"] = int(txn_type == name)
        for c in CATEGORIES:
            f[f"cat_{c}"] = int(op["merchant_category"] == c)
        f["hour"] = ts.hour
        f["day_of_week"] = ts.day_of_week
        f["is_night"] = int(ts.hour in NIGHT_HOURS)

        # Novelty. The very first operation establishes the device and the city, it is not "new".
        f["p2p_recipient_is_new"] = int(txn_type == "p2p_transfer" and op["recipient_id"] not in self.recipients)
        f["merchant_is_new"] = int(txn_type == "card_payment" and op["recipient_id"] not in self.merchants)
        f["device_is_new"] = int(outgoing and has_past and op["device_id"] not in self.devices)
        f["city_is_new"] = int(outgoing and has_past and op["city"] not in self.cities)

        # Network and geography
        network = op["network"]
        for name in NETWORKS:
            f[f"net_{name}"] = int(network == name)
        f["network_is_new"] = int(outgoing and has_past and network != "none" and network not in self.networks)
        f["is_foreign"] = int(country(op["city"]) != "UZ")
        f["country_is_new"] = int(outgoing and has_past and country(op["city"]) not in self.countries)
        km, speed = 0.0, 0.0
        if outgoing and self.last_out_city is not None:
            km = distance_km(self.last_out_city, op["city"])
            hours = max((t - self.last_out_t) / HOUR, 1 / 60)  # at least one minute
            speed = km / hours
        f["km_from_prev"] = km
        f["log_speed_kmh"] = math.log1p(speed)
        f["impossible_travel"] = int(speed > IMPOSSIBLE_SPEED_KMH and km > 300)

        # Deviation from the user's normal
        past_amounts = [r[1] for r in self.recent]
        median = float(np.median(past_amounts)) if past_amounts else amount
        f["amount_vs_median_30d"] = amount / median if median > 0 else 1.0
        if self.last_balance is not None:
            balance_before = self.last_balance
        else:  # no history: balance before = balance after this operation + its amount
            balance_before = float(op["balance_after"]) + (amount if outgoing else -amount)
        f["share_of_balance"] = min(amount / balance_before, 1.0) if outgoing and balance_before > 0 else 0.0
        n_recent = len(self.recent)
        near = sum(self.hour_counts[(ts.hour + d) % 24] for d in (-1, 0, 1))  # this hour +- 1
        f["hour_usual_share"] = near / n_recent if n_recent else 1.0
        f["hour_is_unusual"] = int(n_recent >= MIN_HISTORY_FOR_HOURS and f["hour_usual_share"] < 0.05)

        # Velocity: operations strictly before this one
        n10 = n1 = n24 = new24 = 0
        s1 = s24 = 0.0
        for rt, ramount, _, rnew in reversed(self.recent):
            if rt < t - DAY:
                break
            n24 += 1
            s24 += ramount
            new24 += rnew
            if rt >= t - HOUR:
                n1 += 1
                s1 += ramount
                if rt >= t - 600:
                    n10 += 1
        f["n_txn_10min"] = n10
        f["n_txn_1h"] = n1
        f["log_sum_1h"] = math.log1p(s1)
        f["n_txn_24h"] = n24
        f["log_sum_24h"] = math.log1p(s24)
        # Share of the money that left in the last 24 h, counting this operation
        out_now = s24 + (amount if outgoing else 0.0)
        f["share_out_24h"] = out_now / (balance_before + s24) if balance_before + s24 > 0 else 0.0
        f["log_minutes_since_prev"] = math.log1p((t - self.last_t) / 60) if self.last_t is not None else math.log1p(30 * 24 * 60)
        f["n_new_recipients_24h"] = new24
        first_seen = self.devices.get(op["device_id"])
        f["device_age_days"] = (t - first_seen) / DAY if first_seen is not None else 0.0
        f["n_txn_30d"] = n_recent

        # Money that just came in (salary, loan): is this operation sending it straight out?
        while self.incomes and self.incomes[0][0] < t - DAY:
            self.incomes.popleft()
        in1 = sum(a for it, a in self.incomes if it >= t - HOUR)
        in24 = sum(a for _, a in self.incomes)
        f["log_income_1h"] = math.log1p(in1)
        f["log_income_24h"] = math.log1p(in24)
        f["amount_vs_income_24h"] = amount / in24 if outgoing and in24 > 0 else 0.0
        return f

    def update(self, op):
        """Add `op` to the past. Call AFTER features(op)."""
        t = to_seconds(op["timestamp"])
        self.last_t = t
        self.last_balance = float(op["balance_after"])
        if op["txn_type"] == "income":
            self.incomes.append((t, float(op["amount"])))
            return  # incoming money changes the balance and the incomes window, not the user's habits
        new_recipient = op["txn_type"] == "p2p_transfer" and op["recipient_id"] not in self.recipients
        if op["txn_type"] == "p2p_transfer":
            self.recipients.add(op["recipient_id"])
        elif op["txn_type"] == "card_payment":
            self.merchants.add(op["recipient_id"])
        self.devices.setdefault(op["device_id"], t)
        self.cities.add(op["city"])
        self.countries.add(country(op["city"]))
        if op["network"] != "none":
            self.networks.add(op["network"])
        self.last_out_t, self.last_out_city = t, op["city"]
        hour = pd.Timestamp(op["timestamp"]).hour
        self.recent.append((t, float(op["amount"]), hour, int(new_recipient)))
        self.hour_counts[hour] += 1
        self.n_outgoing += 1


INPUT_COLUMNS = ["timestamp", "amount", "txn_type", "merchant_category", "recipient_id",
                 "device_id", "city", "network", "balance_after"]


def _ops(df):
    """Rows as dicts with only the columns features may use (labels are never passed in)."""
    return df[INPUT_COLUMNS].to_dict("records")


def compute_features(history, txn):
    """For the app: features of one new operation `txn` (dict) given the user's past.

    history: DataFrame of the user's earlier operations in the transactions.parquet format.
    txn: dict with at least INPUT_COLUMNS. balance_after = balance before minus the amount.
    """
    state = UserState()
    if history is not None and len(history):
        for op in _ops(history.sort_values("timestamp", kind="stable")):
            state.update(op)
    return state.features(txn)


def build_features(transactions):
    """For training: features of every operation, each computed from earlier operations only."""
    df = transactions.sort_values(["user_id", "timestamp"], kind="stable")
    rows = []
    for _, user_df in df.groupby("user_id", sort=False):
        state = UserState()
        for op in _ops(user_df):
            rows.append(state.features(op))
            state.update(op)
    out = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    out.insert(0, "txn_id", df["txn_id"].to_numpy())
    assert not set(out.columns) & set(LABEL_COLUMNS), "labels must never be features"
    return out


def main():
    parser = argparse.ArgumentParser(description="Build features.parquet")
    parser.add_argument("--version", default="v2")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    folder = Path(args.data) / args.version
    txns = pd.read_parquet(folder / "transactions.parquet")
    feats = build_features(txns)
    feats.to_parquet(folder / "features.parquet", index=False)
    print(f"{len(feats):,} operations x {len(FEATURE_COLUMNS)} features -> {folder / 'features.parquet'}")


if __name__ == "__main__":
    main()
