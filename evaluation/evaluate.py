"""Evaluation pipeline: one script that scores every model the same way.

Every model saves predictions/<model>_<version>_<split>.csv with two columns:
txn_id and score (0..1, higher = more likely fraud). This script reads ONLY
those files plus the true labels, so all models are compared fairly:
same data, same metrics, same threshold rule.

Run:
    python -m evaluation.evaluate --version v1 --models logreg tree mlp gru rules

Threshold rule: for each model we pick the threshold on VAL so that 1% of
honest operations get blocked, then apply that same threshold to the test
splits. We never look at the test labels to choose anything.

Ties: a model with few distinct scores (a decision tree has ~20) can have
thousands of operations with exactly the threshold score. Blocking all of them
gives far more than 1%, blocking none gives far less, and the comparison with
other models would be unfair. So operations exactly at the threshold are blocked
with a share `tie_share` that makes val FPR exactly 1%. Metrics use the
expected value (an operation at the threshold counts as tie_share of a block),
so the numbers do not depend on a random seed. The strict rule (block only
score > threshold, as the app does) is reported too: *_strict columns.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SPLITS = ["val", "test_seen", "test_unseen"]
MAX_FPR = 0.01  # block at most 1% of honest operations
TOO_GOOD = 0.98  # PR-AUC above this is suspicious (leakage or too easy data)


# ---------------------------------------------------------------- loading

def load_labels(version, data_dir="data"):
    """True answers for every operation + which split its user belongs to."""
    folder = os.path.join(data_dir, version)
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"))
    with open(os.path.join(folder, "splits.json")) as f:
        splits = json.load(f)  # user_id -> train / val / test_seen / test_unseen

    # JSON keys are always strings, so compare user_id as strings
    txns["split"] = txns["user_id"].astype(str).map(splits)
    lost_users = txns.loc[txns["split"].isna(), "user_id"].unique()
    if len(lost_users):
        raise ValueError(f"{len(lost_users)} users are missing in splits.json, e.g. {lost_users[:3]}")
    txns["txn_id"] = txns["txn_id"].astype(str)  # compare ids as text, e.g. "00123" stays "00123"
    # Incoming money (salary, pension) stays in the history but is not scored:
    # training and metrics are only for outgoing operations (team decision)
    txns = txns[txns["txn_type"] != "income"]
    keep = ["txn_id", "user_id", "timestamp", "amount", "is_fraud",
            "fraud_scenario", "attack_id", "split"]
    if "normal_anomaly" in txns.columns:  # type of honest "strange" operation
        keep.append("normal_anomaly")
    return txns[keep]


def load_predictions(path):
    """Read a predictions file and check it follows the contract."""
    preds = pd.read_csv(path, dtype={"txn_id": str})
    if list(preds.columns) != ["txn_id", "score"]:
        raise ValueError(f"{path}: columns must be exactly txn_id, score; got {list(preds.columns)}")
    if preds["txn_id"].duplicated().any():
        raise ValueError(f"{path}: txn_id must be unique")
    if preds["score"].isna().any():
        raise ValueError(f"{path}: score has empty values")
    if (preds["score"] < 0).any() or (preds["score"] > 1).any():
        raise ValueError(f"{path}: score must be between 0 and 1")
    return preds


def join(labels, preds, split):
    """Attach scores to the true labels of one split. Every operation must have a score."""
    part = labels[labels["split"] == split]
    merged = part.merge(preds, on="txn_id", how="left")
    missing = merged["score"].isna().sum()
    if missing:
        raise ValueError(f"{missing} operations of split '{split}' have no score")
    return merged


# ---------------------------------------------------------------- metrics

def pr_auc(y, score):
    """Area under the precision-recall curve. Main metric: works with rare fraud."""
    if y.sum() == 0:
        return float("nan")  # no fraud in this part, PR-AUC is undefined
    return float(average_precision_score(y, score))


def threshold_at_fpr(y, score, max_fpr=MAX_FPR):
    """Threshold such that at most max_fpr of honest operations score ABOVE it.

    Idea: sort honest scores from high to low. We may block k = max_fpr * n_honest
    of them. The threshold is the score of honest operation number k: everything
    strictly above it is blocked.
    """
    honest = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    if len(honest) == 0:
        raise ValueError("no honest operations to choose a threshold on")
    k = int(max_fpr * len(honest))
    return float(honest[min(k, len(honest) - 1)])


def tie_share_at(y, score, thr, max_fpr=MAX_FPR):
    """Share of honest operations exactly AT the threshold to block, so that
    FPR on this data is exactly max_fpr (0 if no ties are needed)."""
    y, score = np.asarray(y), np.asarray(score)
    honest = score[y == 0]
    above = (honest > thr).sum()
    tied = (honest == thr).sum()
    if tied == 0:
        return 0.0
    return float(np.clip((max_fpr * len(honest) - above) / tied, 0.0, 1.0))


def block_prob(score, thr, tie_share=0.0):
    """1 above the threshold, tie_share exactly at it, 0 below."""
    score = np.asarray(score, dtype=float)
    return np.where(score > thr, 1.0, np.where(score == thr, tie_share, 0.0))


def rates_at_threshold(y, score, thr, tie_share=0.0):
    """Recall (share of fraud caught) and FPR (share of honest blocked)."""
    y = np.asarray(y)
    blocked = block_prob(score, thr, tie_share)
    recall = blocked[y == 1].mean() if (y == 1).any() else float("nan")
    fpr = blocked[y == 0].mean() if (y == 0).any() else float("nan")
    return float(recall), float(fpr)


def attack_stats(df, thr, tie_share=0.0):
    """Per attack: caught if at least one of its operations is blocked.

    Also money lost: the amount of fraud operations that went through BEFORE
    the first block (after the block we assume the bank freezes the account).
    With ties these are expected values: P(caught) = 1 - P(no operation blocked),
    and an operation's money is lost with P(none of the earlier ones blocked).
    """
    fraud = df[df["is_fraud"] == 1].sort_values("timestamp")
    if fraud.empty:
        return float("nan"), 0.0, 0.0
    caught, lost, total = 0, 0.0, 0.0
    # An attack is identified by user + attack number, so attacks of different
    # users never merge even if both are numbered "1"
    attacks = fraud.groupby(["user_id", "attack_id"], sort=False)
    for _, attack in attacks:
        b = block_prob(attack["score"], thr, tie_share)  # 1 = blocked, 0 = passed
        amounts = attack["amount"].to_numpy()
        total += amounts.sum()
        # Operation k's money is lost if it AND all operations before it passed
        passed_so_far = np.cumprod(1 - b)
        caught += 1 - np.prod(1 - b)
        lost += float((amounts * passed_so_far).sum())
    return float(caught / attacks.ngroups), float(lost), float(total)


def evaluate_model(labels, model, version, pred_dir="predictions"):
    """All metrics for one model. Returns (main_row, per_scenario_rows)."""
    preds = {}
    for split in SPLITS:
        path = os.path.join(pred_dir, f"{model}_{version}_{split}.csv")
        if os.path.exists(path):
            preds[split] = join(labels, load_predictions(path), split)
    if not preds:
        raise FileNotFoundError(
            f"no files {pred_dir}/{model}_{version}_<split>.csv; run the model first "
            f"(it must save predictions for val, test_seen, test_unseen)")
    if "val" not in preds:
        raise FileNotFoundError(
            f"no {pred_dir}/{model}_{version}_val.csv; the threshold is chosen on val, "
            f"so the model must save predictions for val too")

    val = preds["val"]
    thr = threshold_at_fpr(val["is_fraud"], val["score"])
    tie = tie_share_at(val["is_fraud"], val["score"], thr)
    row = {"model": model, "threshold": round(thr, 4), "tie_share": round(tie, 4)}
    scenario_rows = []

    for split in ["test_seen", "test_unseen"]:
        if split not in preds:
            continue
        df = preds[split]
        recall, fpr = rates_at_threshold(df["is_fraud"], df["score"], thr, tie)
        recall_strict, fpr_strict = rates_at_threshold(df["is_fraud"], df["score"], thr)
        caught, lost, total = attack_stats(df, thr, tie)
        row[f"pr_auc_{split}"] = pr_auc(df["is_fraud"], df["score"])
        row[f"recall_fpr1_{split}"] = recall
        row[f"fpr_{split}"] = fpr
        row[f"recall_strict_{split}"] = recall_strict  # block only score > threshold, as the app
        row[f"fpr_strict_{split}"] = fpr_strict
        row[f"attacks_caught_{split}"] = caught
        row[f"money_lost_uzs_{split}"] = round(lost)
        row[f"money_lost_share_{split}"] = lost / total if total else float("nan")

        # Recall for each fraud scenario separately (main table for the GRU question)
        for scenario, part in df[df["is_fraud"] == 1].groupby("fraud_scenario"):
            r, _ = rates_at_threshold(part["is_fraud"], part["score"], thr, tie)
            scenario_rows.append({"model": model, "split": split,
                                  "scenario": scenario, "recall": r,
                                  "n_operations": len(part)})

    # False blocks on honest but unusual operations (travel, big purchase, ...):
    # all together and for each type separately
    test_parts = [preds[s] for s in ["test_seen", "test_unseen"] if s in preds]
    test = pd.concat(test_parts) if test_parts else pd.DataFrame()
    anomaly_rows = []
    if "normal_anomaly" in test.columns:
        kind = test["normal_anomaly"].fillna("none").astype(str)
        anomalies = test[(test["is_fraud"] == 0) & ~kind.isin(["none", "", "0"])]
        row["fpr_normal_anomalies"] = (
            float(block_prob(anomalies["score"], thr, tie).mean()) if len(anomalies) else float("nan"))
        for anomaly, part in anomalies.groupby("normal_anomaly"):
            anomaly_rows.append({"model": model, "normal_anomaly": anomaly,
                                 "fpr": float(block_prob(part["score"], thr, tie).mean()),
                                 "n_operations": len(part)})

    return row, scenario_rows, anomaly_rows


def accuracy_baseline(labels):
    """'Everything is honest' model: shows why accuracy is useless here."""
    test = labels[labels["split"].isin(["test_seen", "test_unseen"])]
    accuracy = 1 - test["is_fraud"].mean()
    return {"model": "always_honest", "accuracy": accuracy, "recall": 0.0}


# ---------------------------------------------------------------- main

def run(version, models, data_dir="data", pred_dir="predictions", out_dir="evaluation/results"):
    labels = load_labels(version, data_dir)
    main_rows, scenario_rows, anomaly_rows = [], [], []
    for model in models:
        try:
            row, scen, anom = evaluate_model(labels, model, version, pred_dir)
        except FileNotFoundError as e:
            print(f"skip {model}: {e}")
            continue
        main_rows.append(row)
        scenario_rows.extend(scen)
        anomaly_rows.extend(anom)
        for split in ["test_seen", "test_unseen"]:
            value = row.get(f"pr_auc_{split}", 0)
            if value > TOO_GOOD:
                print(f"WARNING: {model} PR-AUC on {split} = {value:.3f}. "
                      "Too good: check for leakage or too easy data.")

    os.makedirs(out_dir, exist_ok=True)
    main = pd.DataFrame(main_rows)
    main.to_csv(os.path.join(out_dir, f"main_{version}.csv"), index=False)

    scen = pd.DataFrame(scenario_rows)
    if not scen.empty:
        # models x scenarios table, one column per split+scenario
        scen = scen.pivot_table(index="model", columns=["split", "scenario"], values="recall")
        scen.to_csv(os.path.join(out_dir, f"by_scenario_{version}.csv"))

    anom = pd.DataFrame(anomaly_rows)
    if not anom.empty:
        # models x anomaly types: share of honest unusual operations blocked by mistake
        anom = anom.pivot_table(index="model", columns="normal_anomaly", values="fpr")
        anom.to_csv(os.path.join(out_dir, f"false_blocks_by_anomaly_{version}.csv"))

    base = accuracy_baseline(labels)
    print(f"\nBaseline 'always honest': accuracy {base['accuracy']:.3f}, recall 0.0 "
          "-> accuracy is useless for fraud\n")
    print("Main comparison:")
    print(main.round(3).to_string(index=False))
    if not scen.empty:
        print("\nRecall by fraud scenario:")
        print(scen.round(3).to_string())
    if not anom.empty:
        print("\nFalse blocks on honest unusual operations, by type:")
        print(anom.round(3).to_string())
    print(f"\nSaved to {out_dir}/")
    return main, scen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare all models on the same data")
    parser.add_argument("--version", required=True, help="data version, e.g. v1")
    parser.add_argument("--models", nargs="+", default=["rules", "logreg", "tree", "mlp", "gru"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pred-dir", default="predictions")
    args = parser.parse_args()
    run(args.version, args.models, args.data_dir, args.pred_dir)
