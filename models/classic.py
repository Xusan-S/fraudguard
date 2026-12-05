"""Classic comparison models: logistic regression and decision tree (scikit-learn).

The models themselves come from scikit-learn (reuse, listed in REUSE.md).
What we do ourselves: feature preparation, the choice of C / depth and of the
imbalance strategy on VAL, the threshold at 1% FPR, experiments E3 and E4,
and the interface the app uses.

Run:
    python -m models.classic --version v1

It trains every setting, logs every run to experiments/log.csv, keeps the best
logreg and the best tree (by PR-AUC on val), saves them to artifacts/ and writes
predictions/<model>_<version>_<split>.csv for evaluate.py.
"""
import argparse
import json
import os
import pickle
from datetime import date, datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from evaluation.evaluate import pr_auc, rates_at_threshold, threshold_at_fpr, tie_share_at

try:  # one shared list of label columns (Andrey's simulator), so nobody uses them as features
    from simulator.generate import LABEL_COLUMNS
except ImportError:
    LABEL_COLUMNS = ["is_fraud", "fraud_scenario", "attack_id", "normal_anomaly"]
AUTHOR = "Aleksandrina"


# ---------------------------------------------------------------- data

def load_dataset(version, data_dir="data"):
    """Features of every operation + its label + its user's split."""
    folder = os.path.join(data_dir, version)
    features = pd.read_parquet(os.path.join(folder, "features.parquet"))
    leaked = [c for c in LABEL_COLUMNS if c in features.columns]
    if leaked:
        raise ValueError(f"label columns inside features: {leaked}. That is data leakage.")
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"),
                           columns=["txn_id", "user_id", "is_fraud", "txn_type"])
    txns = txns[txns["txn_type"] != "income"]  # incoming money is not scored
    with open(os.path.join(folder, "splits.json")) as f:
        splits = json.load(f)
    txns["split"] = txns["user_id"].astype(str).map(splits)
    return features.merge(txns[["txn_id", "is_fraud", "split"]], on="txn_id")


def prepare_X(df, columns=None):
    """Feature table -> numbers only.

    Text columns (like txn_type) become 0/1 columns (one-hot encoding).
    `columns` fixes the column order learned on train, so val/test/app
    always give the model the same columns in the same order.
    """
    X = df.drop(columns=["txn_id", "is_fraud", "split"], errors="ignore")
    X = pd.get_dummies(X, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.fillna(0.0).astype(float)


def undersample(X, y, ratio=10, seed=0):
    """E3 alternative to class weights: keep all fraud, only `ratio` honest per fraud."""
    rng = np.random.default_rng(seed)
    fraud_idx = np.where(y == 1)[0]
    honest_idx = np.where(y == 0)[0]
    n_keep = min(len(honest_idx), ratio * len(fraud_idx))
    keep = np.concatenate([fraud_idx, rng.choice(honest_idx, n_keep, replace=False)])
    return X.iloc[keep], y[keep]


# ---------------------------------------------------------------- model wrapper

class ClassicModel:
    """What the app sees: load(path) and score(history, txn) -> float."""

    def __init__(self, name, estimator, columns, threshold=None, params=None):
        self.name = name
        self.estimator = estimator
        self.columns = list(columns)
        self.threshold = threshold  # chosen on val: block if score > threshold
        self.params = params or {}

    def score_table(self, feature_df):
        """Fraud probability for every row of a feature table."""
        X = prepare_X(feature_df, self.columns)
        return self.estimator.predict_proba(X)[:, 1]

    def score_features(self, feature_row):
        """Fraud probability for one operation given as a dict of features.

        Bad input (a missing feature, text instead of a number, NaN) raises a
        clear ValueError instead of silently giving a wrong score.
        """
        self.check_features(feature_row)
        return float(self.score_table(pd.DataFrame([feature_row]))[0])

    def check_features(self, feature_row):
        text_keys = {k for k, v in feature_row.items() if isinstance(v, str)}
        for k in text_keys:
            if not any(c.startswith(k + "_") for c in self.columns):
                raise ValueError(f"feature '{k}' must be a number, got '{feature_row[k]}'")
        for k, v in feature_row.items():
            if k in text_keys:
                continue
            if isinstance(v, bool):
                continue
            if not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v):
                raise ValueError(f"feature '{k}' must be a finite number, got {v!r}")
        needed = [c for c in self.columns if not any(c.startswith(k + "_") for k in text_keys)]
        missing = [c for c in needed if c not in feature_row]
        if missing:
            raise ValueError(f"missing features: {missing[:5]}")

    def score(self, history, txn):
        """App interface from the contract. Features are computed by the SAME
        function as in training (Andrey's features/), so the app and offline
        scores match."""
        from features.build import compute_features  # Andrey's function, contract 5
        return self.score_features(compute_features(history, txn))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- experiments

def make_estimator(kind, value, balance):
    weights = "balanced" if balance == "class_weight" else None
    if kind == "logreg":
        # Scaling matters for logistic regression: features have very different ranges
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=value, class_weight=weights, max_iter=2000))
    return DecisionTreeClassifier(max_depth=value, class_weight=weights, random_state=0)


def settings():
    """All runs. E3: class weights vs undersampling vs nothing. E4: tree depth 3 vs 8."""
    runs = []
    for C in [0.01, 0.1, 1.0, 10.0]:
        runs.append(("logreg", C, "class_weight", "E3"))
    runs.append(("logreg", 1.0, "undersample", "E3"))
    runs.append(("logreg", 1.0, "none", "E3"))  # no balancing at all, for comparison
    for depth in [3, 8]:
        runs.append(("tree", depth, "class_weight", "E4"))
    runs.append(("tree", 8, "undersample", "E3"))
    runs.append(("tree", 8, "none", "E3"))
    return runs


def append_log(row, path="experiments/log.csv"):
    columns = ["run_id", "date", "author", "model", "data_version", "features", "params",
               "pr_auc_seen", "pr_auc_unseen", "recall_fpr1_seen", "recall_fpr1_unseen", "notes"]
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    pd.DataFrame([row])[columns].to_csv(path, mode="a", header=new, index=False)


def run(version, data_dir="data", pred_dir="predictions", artifacts="artifacts",
        log_path="experiments/log.csv", features_name="all"):
    df = load_dataset(version, data_dir)
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test_seen", "test_unseen"]}
    X_train = prepare_X(parts["train"])
    y_train = parts["train"]["is_fraud"].to_numpy()
    columns = X_train.columns

    best = {}
    counter = {"E3": 0, "E4": 0}
    stamp = date.today().isoformat()
    run_time = datetime.now().strftime("%H%M%S")  # makes run ids unique if the script is run again
    for kind, value, balance, exp in settings():
        X, y = (undersample(X_train, y_train) if balance == "undersample"
                else (X_train, y_train))
        est = make_estimator(kind, value, balance).fit(X, y)
        params = {"C" if kind == "logreg" else "max_depth": value, "balance": balance}
        model = ClassicModel(kind, est, columns, params=params)

        scores = {s: model.score_table(parts[s]) for s in parts if s != "train"}
        val_y = parts["val"]["is_fraud"]
        model.threshold = threshold_at_fpr(val_y, scores["val"])
        # share of operations exactly at the threshold to count as blocked so that val FPR
        # is exactly 1% (matters for the tree: few distinct scores). Same rule as evaluate.py
        tie = tie_share_at(val_y, scores["val"], model.threshold)
        val_pr = pr_auc(val_y, scores["val"])

        result = {}
        for s, short in [("test_seen", "seen"), ("test_unseen", "unseen")]:
            y_s = parts[s]["is_fraud"]
            result[f"pr_auc_{short}"] = round(pr_auc(y_s, scores[s]), 4)
            result[f"recall_fpr1_{short}"] = round(
                rates_at_threshold(y_s, scores[s], model.threshold, tie)[0], 4)

        counter[exp] += 1
        append_log({"run_id": f"{exp}-{counter[exp]:02d}-{kind}-{version}-{stamp}-{run_time}", "date": stamp,
                    "author": AUTHOR, "model": kind, "data_version": version,
                    "features": features_name,
                    "params": ";".join(f"{k}={v}" for k, v in params.items()),
                    **result, "notes": f"val_pr_auc={val_pr:.4f}"}, log_path)
        print(f"{kind:6s} {params}  val PR-AUC {val_pr:.3f}")

        # Choose the best setting ONLY by val, never by test
        if kind not in best or val_pr > best[kind][0]:
            best[kind] = (val_pr, model, scores)

    os.makedirs(pred_dir, exist_ok=True)
    for kind, (val_pr, model, scores) in best.items():
        model.save(os.path.join(artifacts, f"{kind}.pkl"))
        for s, sc in scores.items():
            pd.DataFrame({"txn_id": parts[s]["txn_id"].to_numpy(), "score": sc}).to_csv(
                os.path.join(pred_dir, f"{kind}_{version}_{s}.csv"), index=False)
        print(f"best {kind}: {model.params}, val PR-AUC {val_pr:.3f}, "
              f"threshold {model.threshold:.4f} -> artifacts/{kind}.pkl")

    # Top splits of the best tree: which features it uses first (for slides and Q&A)
    tree = best["tree"][1]
    text = export_text(tree.estimator, feature_names=list(columns), max_depth=3)
    os.makedirs("evaluation/results", exist_ok=True)
    with open(f"evaluation/results/tree_top_splits_{version}.txt", "w") as f:
        f.write(text)
    print("\nTop splits of the tree:\n" + text)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train logistic regression and decision tree")
    parser.add_argument("--version", required=True)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    # Import from the module, not from __main__: then pickle saves the model as
    # models.classic.ClassicModel and the app can load it (see tests/test_classic.py)
    from models.classic import run as run_from_module
    run_from_module(args.version, args.data_dir)
