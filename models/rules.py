"""Rules baseline: hand-written risk score, no machine learning.

The signals and their weights are in features/explain.py (the same list explain() uses).
Risk = 1 - (1 - w1*s1) * (1 - w2*s2) * ...   ("noisy OR")
Every unusual thing raises the risk, several together raise it more, and the score stays in 0..1.
The score is continuous on purpose: evaluate.py blocks only scores strictly above the threshold,
so a score with a few fixed values would lose recall on ties.
Weights were set by hand and checked on VAL only, never on test.

    python -m models.rules --version v2
        -> predictions/rules_v2_{val,test_seen,test_unseen}.csv  (contract 4)
        -> artifacts/rules.json (threshold chosen on val: at most 1% of honest operations blocked)
        -> a row in experiments/log.csv

In the app (contract 5):
    scorer = load("artifacts/rules.json")
    p = scorer.score(history, txn)
    blocked = p > scorer.threshold
"""
import argparse
import csv
import datetime
import json
import os

import numpy as np
import pandas as pd

from features.build import compute_features
from features.explain import SIGNALS, contributions

SPLITS = ["val", "test_seen", "test_unseen"]


def risk(f):
    """Noisy-OR of all signal contributions. Works on one operation (dict) or a DataFrame."""
    keep = 1.0
    for c in contributions(f).values():
        keep = keep * (1.0 - c)
    return (1.0 - keep) * (1 - f["is_income"])  # income is not scored


class RulesScorer:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def score(self, history, txn):
        return float(risk(compute_features(history, txn)))

    def score_features(self, feats):
        """Vectorised: risk for every row of a features DataFrame."""
        return np.asarray(risk(feats), dtype=float)


def load(path="artifacts/rules.json"):
    """Contract 5: load(path) -> object with .score(history, txn) and .threshold."""
    with open(path, encoding="utf-8") as f:
        return RulesScorer(json.load(f)["threshold"])


def threshold_at_fpr(y, score, max_fpr=0.01):
    """Same rule as evaluation/evaluate.py: at most 1% of honest operations score above it."""
    honest = np.sort(score[y == 0])[::-1]
    return float(honest[min(int(max_fpr * len(honest)), len(honest) - 1)])


def main():
    from sklearn.metrics import average_precision_score

    p = argparse.ArgumentParser(description="Rules baseline: predictions for evaluate.py")
    p.add_argument("--version", default="v2")
    p.add_argument("--data", default="data")
    p.add_argument("--author", default="Andrey")
    a = p.parse_args()

    folder = os.path.join(a.data, a.version)
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"),
                           columns=["txn_id", "user_id", "txn_type", "is_fraud"])
    feats = pd.read_parquet(os.path.join(folder, "features.parquet"))
    with open(os.path.join(folder, "splits.json")) as f:
        splits = json.load(f)
    d = txns.merge(feats, on="txn_id", validate="one_to_one")
    d = d[d["txn_type"] != "income"].copy()  # income is not scored (team decision)
    d["split"] = d["user_id"].astype(str).map(splits)

    scorer = RulesScorer()
    d["score"] = scorer.score_features(d)

    val = d[d["split"] == "val"]
    scorer.threshold = threshold_at_fpr(val["is_fraud"].to_numpy(), val["score"].to_numpy())
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/rules.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": scorer.threshold,
                   "weights": {name: w for name, (w, _, _) in SIGNALS.items()}}, f, indent=1)

    os.makedirs("predictions", exist_ok=True)
    metrics = {}
    for split in SPLITS:
        part = d[d["split"] == split]
        part[["txn_id", "score"]].to_csv(f"predictions/rules_{a.version}_{split}.csv", index=False)
        y, s = part["is_fraud"].to_numpy(), part["score"].to_numpy()
        metrics[split] = (average_precision_score(y, s), float((s[y == 1] > scorer.threshold).mean()))
        print(f"{split:12s} PR-AUC {metrics[split][0]:.3f}   recall at FPR 1% {metrics[split][1]:.3f}")
    print(f"threshold {scorer.threshold:.4f} -> artifacts/rules.json, predictions/rules_{a.version}_*.csv")

    today = datetime.date.today().isoformat()
    row = [f"rules-{today}", today, a.author, "rules", a.version, "all", "hand-set weights (features/explain.py)",
           f"{metrics['test_seen'][0]:.4f}", f"{metrics['test_unseen'][0]:.4f}",
           f"{metrics['test_seen'][1]:.3f}", f"{metrics['test_unseen'][1]:.3f}",
           f"val PR-AUC {metrics['val'][0]:.4f}"]
    with open("experiments/log.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


if __name__ == "__main__":
    main()
