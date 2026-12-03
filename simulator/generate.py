"""Generate the dataset: data/<version>/transactions.parquet, splits.json, meta.json.

    python -m simulator.generate                          # full data from configs/simulator.yaml
    python -m simulator.generate --n-users 200            # quick small data for testing code
    python -m simulator.generate --no-normal-anomalies    # E2: data without honest anomalies

Every user gets their own random generators built from (seed, user index), so the
same config always gives the same data, and turning normal anomalies off does not
change the users or the attacks, only removes the anomalies.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from simulator.normal import add_normal_anomalies, assign_networks, normal_events
from simulator.scenarios import SCENARIOS
from simulator.users import make_user

# Contract 1 from the technical plan, in this order
CONTRACT_COLUMNS = [
    "txn_id", "user_id", "timestamp", "amount", "txn_type", "merchant_category", "recipient_id",
    "device_id", "city", "network", "balance_after", "is_fraud", "fraud_scenario", "attack_id",
]
# Extra label column (like is_fraud: NEVER use it as a feature). Needed for "FPR on normal anomalies".
EXTRA_COLUMNS = ["normal_anomaly"]
LABEL_COLUMNS = ["is_fraud", "fraud_scenario", "attack_id", "normal_anomaly"]

MIN_AMOUNT = 100.0  # UZS


def load_config(path="configs/simulator.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def assign_splits(n_users, fractions, seed):
    """Split by USERS: one person's past and future never end up in different parts."""
    rng = np.random.default_rng([seed, 10**6])
    order = rng.permutation(n_users)
    names = list(fractions)
    bounds = np.round(np.cumsum([fractions[s] for s in names]) * n_users).astype(int)
    split_of = [None] * n_users
    start = 0
    for name, end in zip(names, bounds):
        for i in order[start:end]:
            split_of[i] = name
        start = end
    return split_of


def apply_balance(user, events):
    """Go through the user's operations in time order and keep the balance.

    A payment bigger than the balance is declined, so it does not appear in the data.
    `frac` operations (fraud, big purchase) get their real amount here.
    """
    balance = user.start_balance
    rows = []
    for e in sorted(events, key=lambda e: e["t"]):
        if e["txn_type"] == "income":
            amount = round(e["amount"] / 100) * 100
            balance += amount
        else:
            if e["frac"] is not None:
                amount = np.floor(e["frac"] * balance / 100) * 100
            else:
                amount = round(e["amount"] / 100) * 100
                if e["cap_frac"] is not None:  # e.g. investment scam: never more than 90% of the balance
                    amount = min(amount, np.floor(e["cap_frac"] * balance / 100) * 100)
            if amount < MIN_AMOUNT or amount > balance:
                continue
            balance -= amount
        row = {k: v for k, v in e.items() if k not in ("frac", "cap_frac")}
        row["amount"] = float(amount)
        row["balance_after"] = float(balance)
        row["user_id"] = user.user_id
        rows.append(row)
    return rows


def simulate_user(idx, split, cfg):
    rng_user = np.random.default_rng([cfg["seed"], idx, 0])
    rng_anomaly = np.random.default_rng([cfg["seed"], idx, 1])
    rng_fraud = np.random.default_rng([cfg["seed"], idx, 2])
    rng_network = np.random.default_rng([cfg["seed"], idx, 3])

    names = list(cfg["personas"])
    shares = np.array([cfg["personas"][n]["share"] for n in names], dtype=float)
    persona_name = names[rng_user.choice(len(names), p=shares / shares.sum())]
    persona = cfg["personas"][persona_name]

    user = make_user(idx, persona_name, persona, cfg, rng_user)
    events = normal_events(user, persona, cfg, rng_user)
    if cfg["normal_anomalies"]:
        add_normal_anomalies(events, user, persona, cfg, rng_anomaly)

    fraud = cfg["fraud"]
    if rng_fraud.random() < fraud["attacked_user_share"]:
        pool = fraud["unseen_scenarios"] if split == "test_unseen" else fraud["seen_scenarios"]
        # who gets which scheme depends on the persona (e.g. pensioners get more phone scams)
        weights = np.array([fraud["persona_weights"].get(persona_name, {}).get(s, 1.0) for s in pool])
        name = pool[rng_fraud.choice(len(pool), p=weights / weights.sum())]
        events += SCENARIOS[name](user, persona, fraud["scenarios"][name], cfg, rng_fraud,
                                  attack_id=idx + 1, events=events)

    assign_networks(events, user, cfg, rng_network)
    return user, apply_balance(user, events)


def generate(cfg):
    """Returns (transactions DataFrame, {user_id: split}, {user_id: persona})."""
    n = cfg["n_users"]
    split_of = assign_splits(n, cfg["splits"], cfg["seed"])
    rows, splits, personas = [], {}, {}
    for idx in range(n):
        user, user_rows = simulate_user(idx, split_of[idx], cfg)
        splits[user.user_id] = split_of[idx]
        personas[user.user_id] = user.persona
        rows.extend(user_rows)

    df = pd.DataFrame(rows)
    df = df.sort_values(["user_id", "t"], kind="stable").reset_index(drop=True)
    df["timestamp"] = pd.Timestamp(cfg["start_date"]) + pd.to_timedelta(df["t"], unit="s")
    df["txn_id"] = np.arange(1, len(df) + 1, dtype=np.int64)
    df["is_fraud"] = df["is_fraud"].astype(np.int64)
    df["attack_id"] = df["attack_id"].astype(np.int64)
    df = df[CONTRACT_COLUMNS + EXTRA_COLUMNS]
    return df, splits, personas


def summary(df, splits):
    split = df["user_id"].map(splits)
    attacks = df[df["is_fraud"] == 1].drop_duplicates("attack_id")
    lines = [
        f"operations: {len(df):,}   users: {df['user_id'].nunique():,}",
        f"fraud operations: {df['is_fraud'].sum():,} ({df['is_fraud'].mean():.2%})   attacks: {len(attacks):,}",
        "attacks by scenario and split:",
        pd.crosstab(attacks["fraud_scenario"], attacks["user_id"].map(splits)).to_string(),
        "operations by type:",
        df["txn_type"].value_counts().to_string(),
        "normal anomalies (operations):",
        df.loc[df["normal_anomaly"] != "none", "normal_anomaly"].value_counts().to_string(),
        "fraud share by split:",
        df.groupby(split)["is_fraud"].mean().map("{:.2%}".format).to_string(),
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="FraudGuard transaction simulator")
    parser.add_argument("--config", default="configs/simulator.yaml")
    parser.add_argument("--version", help="output folder name, default: version from the config")
    parser.add_argument("--n-users", type=int, help="override n_users (small data for quick tests)")
    parser.add_argument("--no-normal-anomalies", action="store_true", help="E2: honest anomalies off")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.n_users:
        cfg["n_users"] = args.n_users
    if args.no_normal_anomalies:
        cfg["normal_anomalies"] = False
    version = args.version or cfg["version"]

    df, splits, personas = generate(cfg)

    out = Path(args.out) / version
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "transactions.parquet", index=False)
    with open(out / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
    meta = {"config": cfg, "personas": personas, "n_operations": len(df),
            "fraud_share": float(df["is_fraud"].mean())}
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)

    print(summary(df, splits))
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()
