"""Tiny FAKE dataset in the contract format, only for testing code.

This is NOT the real simulator (that is Andrey's simulator/). It exists so that
evaluate.py and the classic models can be tested before the real data is ready.

Run `python -m tests.fake_data` to write data/fake/ (transactions, splits, features).
"""
import json
import os

import numpy as np
import pandas as pd

SEEN = ["ato_cashout", "card_testing", "sim_swap"]
UNSEEN = ["slow_drain", "social_engineering"]


def make_fake_dataset(folder, n_users=300, txns_per_user=40, seed=0):
    rng = np.random.default_rng(seed)
    users = np.arange(n_users)
    rng.shuffle(users)
    cut = np.cumsum([int(0.60 * n_users), int(0.15 * n_users), int(0.15 * n_users)])
    split_of = {}
    for i, u in enumerate(users):
        split_of[int(u)] = ("train" if i < cut[0] else "val" if i < cut[1]
                            else "test_seen" if i < cut[2] else "test_unseen")

    rows, attack_id, txn_id = [], 0, 0
    start = pd.Timestamp("2026-09-01")
    for u in range(n_users):
        t = start + pd.Timedelta(hours=float(rng.uniform(0, 24)))
        # 15% of users get one attack near the end of their history
        attacked = rng.random() < 0.15
        scenarios = UNSEEN if split_of[u] == "test_unseen" else SEEN
        scenario = rng.choice(scenarios)
        attack_start = txns_per_user - int(rng.integers(2, 5))
        if attacked:
            attack_id += 1
        for k in range(txns_per_user):
            t += pd.Timedelta(hours=float(rng.exponential(24)))
            fraud = attacked and k >= attack_start
            income = (not fraud) and k % 10 == 0  # salary / pension now and then
            anomaly = "none"
            if not fraud and not income and rng.random() < 0.03:
                anomaly = rng.choice(["travel", "big_purchase", "night_transfer", "new_device", "new_merchant"])
            amount = float(rng.lognormal(11, 0.6))  # around 60 000 UZS
            if fraud or anomaly == "big_purchase":
                amount *= rng.uniform(2, 6)
            rows.append({
                "txn_id": txn_id, "user_id": u, "timestamp": t, "amount": round(amount),
                "txn_type": ("income" if income else "p2p_transfer" if fraud
                             else rng.choice(["card_payment", "p2p_transfer"])),
                "is_fraud": int(fraud),
                "fraud_scenario": scenario if fraud else "none",
                "attack_id": attack_id if fraud else -1,
                "normal_anomaly": anomaly,
            })
            txn_id += 1

    txns = pd.DataFrame(rows).sort_values(["user_id", "timestamp"])

    # Fake features: fraud and anomalies both look unusual, so the task is not trivial
    unusual = (txns["is_fraud"] == 1) | (txns["normal_anomaly"] != "none")
    n = len(txns)
    features = pd.DataFrame({
        "txn_id": txns["txn_id"],
        "log_amount": np.log(txns["amount"]),
        "amount_vs_median": np.where(unusual, rng.uniform(1.5, 6, n), rng.uniform(0.3, 2.5, n)),
        "is_new_recipient": np.where(txns["is_fraud"] == 1, rng.random(n) < 0.7, rng.random(n) < 0.1).astype(int),
        "is_new_device": np.where(unusual, rng.random(n) < 0.5, rng.random(n) < 0.02).astype(int),
        "n_txn_1h": rng.poisson(np.where(txns["is_fraud"] == 1, 2.0, 0.3)),
        "hour": rng.integers(0, 24, n),
        "txn_type": txns["txn_type"],  # a text column, to test one-hot encoding
    })

    os.makedirs(folder, exist_ok=True)
    txns.to_parquet(os.path.join(folder, "transactions.parquet"), index=False)
    features.to_parquet(os.path.join(folder, "features.parquet"), index=False)
    with open(os.path.join(folder, "splits.json"), "w") as f:
        json.dump({str(u): s for u, s in split_of.items()}, f)
    return txns, features, split_of


if __name__ == "__main__":
    make_fake_dataset("data/fake")
    print("wrote data/fake/")
