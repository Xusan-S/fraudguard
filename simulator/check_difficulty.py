"""Is the data too easy? Quick models on our features, single rules and a leak scan.

    python -m simulator.check_difficulty --version v2               # logistic regression
    python -m simulator.check_difficulty --version v2 --boosting    # + gradient boosting (~1 min)

This is NOT one of our 5 models, only a sanity check of the data (risk "data too easy"
in the plan). Targets: PR-AUC on test_seen around 0.8-0.9, low on test_unseen, no single
feature and no "pure segment" that gives fraud away.
Every number in simulator/README.md and docs/data_design.md comes from this script.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SINGLE_RULES = {
    "device younger than 1 day": lambda d: (d["device_age_days"] < 1).astype(float),
    "impossible travel": lambda d: d["impossible_travel"].astype(float),
    "datacenter network": lambda d: d["net_datacenter"].astype(float),
    "3+ operations in 10 min": lambda d: (d["n_txn_10min"] >= 3).astype(float),
    "new p2p recipient": lambda d: d["p2p_recipient_is_new"].astype(float),
    "> 50% of the balance": lambda d: (d["share_of_balance"] > 0.5).astype(float),
    "sends > 50% of fresh income": lambda d: (d["amount_vs_income_24h"] > 0.5).astype(float),
}
RAW_COLUMNS = ["txn_type", "merchant_category", "network", "city"]


def load(version, data_dir="data"):
    folder = Path(data_dir) / version
    txns = pd.read_parquet(folder / "transactions.parquet")
    feats = pd.read_parquet(folder / "features.parquet")
    splits = json.loads((folder / "splits.json").read_text())
    keep = ["txn_id", "user_id", "txn_type", "merchant_category", "network", "city",
            "is_fraud", "fraud_scenario", "attack_id", "normal_anomaly"]
    d = txns[keep].merge(feats, on="txn_id")
    d = d[d["txn_type"] != "income"].copy()  # income is not scored (team decision)
    d["split"] = d["user_id"].map(splits)
    # which variant of a scheme / honest look-alike (only for the breakdowns below)
    loan_attacks = set(txns.loc[txns["merchant_category"].eq("microloan") & txns["is_fraud"].eq(1), "attack_id"])
    d["se_variant"] = np.where(d["attack_id"].isin(loan_attacks), "loan", "safe_account / invoice")
    d["loan_variant"] = np.where(d["txn_type"] == "card_payment", "purchase",
                                 np.where(d["p2p_recipient_is_new"] == 1, "p2p to a new person", "p2p to a known person"))
    return d, [c for c in feats.columns if c != "txn_id"]


def threshold_at_fpr1(model, val, features):
    """Block at most 1% of honest operations on val (same rule as evaluation/evaluate.py)."""
    score = model.predict_proba(val[features])[:, 1]
    honest = np.sort(score[val["is_fraud"].to_numpy() == 0])[::-1]
    return honest[int(0.01 * len(honest))]


def report(name, model, d, features):
    val = d[d["split"] == "val"]
    thr = threshold_at_fpr1(model, val, features)
    print(f"\n{name}")
    for split in ["test_seen", "test_unseen"]:
        part = d[d["split"] == split]
        score = model.predict_proba(part[features])[:, 1]
        y = part["is_fraud"].to_numpy()
        recall = (score[y == 1] > thr).mean()
        print(f"  {split:12s} PR-AUC {average_precision_score(y, score):.3f}   recall@FPR1% {recall:.3f}")
        blocked = pd.Series(score > thr, index=part.index)
        for scen, rec in blocked[part["is_fraud"] == 1].groupby(part["fraud_scenario"]).mean().items():
            print(f"      {scen:20s} recall@FPR1% {rec:.2f}")
        se = part["fraud_scenario"] == "social_engineering"
        if se.any():
            print("      social_engineering by variant:",
                  blocked[se].groupby(part.loc[se, "se_variant"]).mean().round(2).to_dict())

    test = d[d["split"].isin(["test_seen", "test_unseen"])]
    blocked = pd.Series(model.predict_proba(test[features])[:, 1] > thr, index=test.index)
    honest_anom = (test["is_fraud"] == 0) & (test["normal_anomaly"] != "none")
    print("  false blocks on normal anomalies (test):",
          blocked[honest_anom].groupby(test.loc[honest_anom, "normal_anomaly"]).mean().round(2).to_dict())
    own_loan = (test["is_fraud"] == 0) & (test["normal_anomaly"] == "own_loan")
    print("  own_loan false blocks by variant:",
          blocked[own_loan].groupby(test.loc[own_loan, "loan_variant"]).mean().round(2).to_dict())


def pure_segments(d, min_n=20, min_fraud=0.8):
    """Values of raw columns (and pairs of them) and binary features where almost every
    operation is fraud. Any such segment is a leak: one value gives the answer away."""
    rows = []
    groups = [[c] for c in RAW_COLUMNS] + [list(p) for p in itertools.combinations(RAW_COLUMNS, 2)]
    for cols in groups:
        g = d.groupby(cols)["is_fraud"].agg(["mean", "size"])
        rows += [("+".join(cols), str(k), m, n) for k, (m, n) in g.iterrows()]
    binary = [c for c in d.columns if c.startswith(("net_", "cat_", "is_")) or c.endswith("_is_new")]
    for c in binary:
        if c in ("is_fraud",) or not set(d[c].unique()) <= {0, 1}:
            continue
        part = d[d[c] == 1]
        if len(part):
            rows.append((c, "1", part["is_fraud"].mean(), len(part)))
    r = pd.DataFrame(rows, columns=["column", "value", "fraud_share", "n"])
    return r[(r["n"] >= min_n) & (r["fraud_share"] >= min_fraud)].sort_values("fraud_share", ascending=False)


def combo_segments(d, min_n=20, min_fraud=0.95):
    """3-way combinations of raw columns and novelty flags with >= 95% fraud. Some are fine:
    "new device + server abroad + new recipient" is simply what an account takeover looks like.
    A combination that does NOT describe a scheme (e.g. a city + a category) would be a leak."""
    cols = RAW_COLUMNS + ["is_night", "device_is_new", "p2p_recipient_is_new", "merchant_is_new"]
    rows = []
    for combo in itertools.combinations(cols, 3):
        g = d.groupby(list(combo))["is_fraud"].agg(["mean", "size"])
        g = g[(g["size"] >= min_n) & (g["mean"] >= min_fraud)]
        rows += [("+".join(combo), str(k), m, n) for k, (m, n) in g.iterrows()]
    return pd.DataFrame(rows, columns=["columns", "values", "fraud_share", "n"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2")
    parser.add_argument("--data", default="data")
    parser.add_argument("--boosting", action="store_true", help="also gradient boosting (non-linear)")
    args = parser.parse_args()
    d, features = load(args.version, args.data)
    train = d[d["split"] == "train"]
    print(f"fraud share (outgoing): {d['is_fraud'].mean():.2%}")

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    report("Logistic regression on all features", logreg.fit(train[features], train["is_fraud"]), d, features)
    if args.boosting:
        boosting = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        report("Gradient boosting on all features", boosting.fit(train[features], train["is_fraud"]), d, features)

    print("\nSingle rules on test_seen (PR-AUC; a rule that catches everything = data too easy)")
    part = d[d["split"] == "test_seen"]
    for name, rule in SINGLE_RULES.items():
        print(f"  {name:28s} {average_precision_score(part['is_fraud'], rule(part)):.3f}")

    segments = pure_segments(d)
    leaks = segments[segments["fraud_share"] >= 0.95]
    strong = segments[segments["fraud_share"] < 0.95]
    print("\nLeaks: segments with >= 20 operations and >= 95% fraud (must be none):")
    print(leaks.to_string(index=False) if len(leaks) else "  none")
    print("Strong signals: 80-95% fraud (fine if it is realistic, e.g. electronics from a server IP):")
    print(strong.to_string(index=False) if len(strong) else "  none")
    combos = combo_segments(d)
    print("3-way combinations with >= 95% fraud (review: fine only if they describe the scheme itself):")
    print(combos.to_string(index=False) if len(combos) else "  none")


if __name__ == "__main__":
    main()
