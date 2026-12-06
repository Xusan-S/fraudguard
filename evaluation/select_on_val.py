"""Choose the final model on VAL only. Test splits are never read here.

    python -m evaluation.select_on_val --version v2 --models rules logreg tree mlp gru gru_s1 gru_s2

Main rule (team decision): the best PR-AUC on val. If two models are almost equal, the second
look is how EARLY an attack is stopped, because that is what saves money:
    - first_op_pr_auc: PR-AUC on the first fraud operation of every attack + all honest operations.
      Later operations of an attack are easy for every model (the history already shows the attack),
      so this is the honest measure of catching an attack before it starts.
    - attacks_caught, money_lost_share: at the val threshold (at most 1% of honest operations blocked).
Same metric code and threshold rule as evaluation/evaluate.py.
"""
import argparse
import os

import numpy as np
import pandas as pd

from evaluation.evaluate import (attack_stats, join, load_labels, load_predictions, pr_auc,
                                 rates_at_threshold, threshold_at_fpr, tie_share_at)


def first_op_mask(df):
    """True for honest operations and for the FIRST fraud operation of each attack."""
    fraud = df[df["is_fraud"] == 1].sort_values("timestamp")
    first_idx = fraud.groupby(["user_id", "attack_id"]).head(1).index
    return (df["is_fraud"] == 0) | df.index.isin(first_idx)


def val_row(labels, model, version, pred_dir="predictions"):
    path = os.path.join(pred_dir, f"{model}_{version}_val.csv")
    df = join(labels, load_predictions(path), "val").reset_index(drop=True)
    y, s = df["is_fraud"].to_numpy(), df["score"].to_numpy()
    thr = threshold_at_fpr(y, s)
    tie = tie_share_at(y, s, thr)
    recall, fpr = rates_at_threshold(y, s, thr, tie)
    caught, lost, total = attack_stats(df, thr, tie)
    m = first_op_mask(df).to_numpy()
    first_recall, _ = rates_at_threshold(y[m], s[m], thr, tie)
    return {"model": model, "val_pr_auc": round(pr_auc(y, s), 4),
            "val_first_op_pr_auc": round(pr_auc(y[m], s[m]), 4),
            "val_recall_fpr1": round(recall, 3), "val_first_op_recall_fpr1": round(first_recall, 3),
            "val_attacks_caught": round(caught, 3),
            "val_money_lost_share": round(lost / total, 3) if total else float("nan")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v2")
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    labels = load_labels(a.version)
    rows = []
    for model in a.models:
        try:
            rows.append(val_row(labels, model, a.version))
        except FileNotFoundError as e:
            print(f"skip {model}: {e}")
    table = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    pd.set_option("display.width", 200)
    print("VAL only (test is not read):\n")
    print(table.to_string(index=False))
    os.makedirs("evaluation/results", exist_ok=True)
    table.to_csv(f"evaluation/results/select_on_val_{a.version}.csv", index=False)


if __name__ == "__main__":
    main()
