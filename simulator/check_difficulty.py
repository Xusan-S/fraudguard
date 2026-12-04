"""Is the data too easy? A quick logistic regression on our features + single rules.

    python -m simulator.check_difficulty --version v2

This is NOT one of our 5 models, only a sanity check of the data (risk "data too easy"
in the plan). Targets: logreg PR-AUC on test_seen around 0.8-0.9, low on test_unseen,
no single feature that catches everything.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SINGLE_RULES = {
    "device younger than 1 day": lambda d: (d["device_age_days"] < 1).astype(float),
    "impossible travel": lambda d: d["impossible_travel"].astype(float),
    "3+ operations in 10 min": lambda d: (d["n_txn_10min"] >= 3).astype(float),
    "new p2p recipient": lambda d: d["p2p_recipient_is_new"].astype(float),
    "> 50% of the balance": lambda d: (d["share_of_balance"] > 0.5).astype(float),
    "sends > 50% of fresh income": lambda d: (d["amount_vs_income_24h"] > 0.5).astype(float),
    "datacenter network": lambda d: d["net_datacenter"].astype(float),
}


def load(version, data_dir="data"):
    folder = Path(data_dir) / version
    txns = pd.read_parquet(folder / "transactions.parquet")
    feats = pd.read_parquet(folder / "features.parquet")
    splits = json.loads((folder / "splits.json").read_text())
    d = txns[["txn_id", "user_id", "txn_type", "is_fraud", "fraud_scenario", "normal_anomaly"]].merge(feats, on="txn_id")
    d = d[d["txn_type"] != "income"].copy()  # income is not scored (team decision)
    d["split"] = d["user_id"].map(splits)
    return d, [c for c in feats.columns if c != "txn_id"]


def recall_at_fpr(y, score, thr):
    return float((score[y == 1] > thr).mean()) if (y == 1).any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    d, features = load(args.version, args.data)
    train, val = d[d["split"] == "train"], d[d["split"] == "val"]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    model.fit(train[features], train["is_fraud"])
    val_score = model.predict_proba(val[features])[:, 1]
    honest = np.sort(val_score[val["is_fraud"].to_numpy() == 0])[::-1]
    thr = honest[int(0.01 * len(honest))]  # block at most 1% of honest operations on val

    print(f"fraud share (outgoing): {d['is_fraud'].mean():.2%}\n")
    print("Logistic regression on all features")
    for split in ["test_seen", "test_unseen"]:
        part = d[d["split"] == split]
        score = model.predict_proba(part[features])[:, 1]
        y = part["is_fraud"].to_numpy()
        print(f"  {split:12s} PR-AUC {average_precision_score(y, score):.3f}   recall@FPR1% {recall_at_fpr(y, score, thr):.3f}")
        for scen in sorted(part.loc[part["is_fraud"] == 1, "fraud_scenario"].unique()):
            m = (part["fraud_scenario"] == scen).to_numpy()
            print(f"      {scen:20s} recall@FPR1% {(score[m] > thr).mean():.2f}")
        anom = part["normal_anomaly"].to_numpy()
        if split == "test_seen":
            test = d[d["split"].isin(["test_seen", "test_unseen"])]
            ts = model.predict_proba(test[features])[:, 1]
            blocked = pd.Series(ts > thr, index=test.index)
            fpr = blocked[(test["is_fraud"] == 0) & (test["normal_anomaly"] != "none")].groupby(test["normal_anomaly"]).mean()
            print("  false blocks on normal anomalies (test):", fpr.round(2).to_dict())

    print("\nSingle rules on test_seen (PR-AUC; a rule that catches everything = data too easy)")
    part = d[d["split"] == "test_seen"]
    for name, rule in SINGLE_RULES.items():
        print(f"  {name:28s} {average_precision_score(part['is_fraud'], rule(part)):.3f}")


if __name__ == "__main__":
    main()
