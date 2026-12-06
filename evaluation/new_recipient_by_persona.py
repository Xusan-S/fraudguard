"""Are honest transfers to NEW recipients blocked more for some personas?

Checks a claim from the manual demo tests ("pensioners and entrepreneurs can't send anything
to a new person") on the whole test_seen split instead of 4 demo clients.
Threshold: chosen on val at 1% FPR, as in evaluation/evaluate.py; app rule: block if score > threshold.

    python -m evaluation.new_recipient_by_persona --version v2 --models rules logreg tree mlp gru_s2
"""
import argparse
import json
import os

import pandas as pd

from evaluation.evaluate import load_labels, load_predictions, join, threshold_at_fpr


def main(version, models, data_dir="data", pred_dir="predictions"):
    labels = load_labels(version, data_dir)
    folder = os.path.join(data_dir, version)
    with open(os.path.join(folder, "meta.json")) as f:
        personas = json.load(f)["personas"]
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"),
                           columns=["txn_id", "txn_type", "balance_after"])
    feats = pd.read_parquet(os.path.join(folder, "features.parquet"),
                            columns=["txn_id", "p2p_recipient_is_new"])
    for df in (txns, feats):
        df["txn_id"] = df["txn_id"].astype(str)

    rows = []
    for model in models:
        # exact threshold from val (main_<version>.csv keeps it rounded to 4 digits, and for the tree
        # thousands of operations sit exactly at the threshold, so rounding flips them to "blocked")
        val = join(labels, load_predictions(os.path.join(pred_dir, f"{model}_{version}_val.csv")), "val")
        thr = threshold_at_fpr(val["is_fraud"], val["score"])
        preds = load_predictions(os.path.join(pred_dir, f"{model}_{version}_test_seen.csv"))
        d = join(labels, preds, "test_seen").merge(txns, on="txn_id").merge(feats, on="txn_id")
        d = d[(d["txn_type"] == "p2p_transfer") & (d["p2p_recipient_is_new"] == 1)].copy()
        d["persona"] = d["user_id"].astype(str).map(personas)
        d["blocked"] = d["score"] > thr
        share = d["amount"] / (d["balance_after"] + d["amount"]).clip(lower=1)
        d["size"] = pd.cut(share, [0, 0.1, 0.3, 1.01], labels=["<10%", "10-30%", ">30%"])
        honest = d[d["is_fraud"] == 0]
        for (persona, size), g in honest.groupby(["persona", "size"], observed=True):
            rows.append({"model": model, "persona": persona, "size": size,
                         "n_honest": len(g), "blocked": g["blocked"].mean()})
        for persona, g in d[d["is_fraud"] == 1].groupby("persona"):
            rows.append({"model": model, "persona": persona, "size": "FRAUD caught",
                         "n_honest": len(g), "blocked": g["blocked"].mean()})

    out = pd.DataFrame(rows)
    table = out.pivot_table(index=["persona", "size"], columns="model", values="blocked")
    counts = out.groupby(["persona", "size"])["n_honest"].first()
    table.insert(0, "n", counts)
    print("Share blocked: honest transfers to a NEW recipient in test_seen, by persona and size")
    print("(size = amount / balance before the transfer; 'FRAUD caught' rows = fraud transfers to new people)\n")
    print(table[["n"] + models].round(3).to_string())
    os.makedirs("evaluation/results", exist_ok=True)
    table.to_csv(f"evaluation/results/new_recipient_by_persona_{version}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v2")
    p.add_argument("--models", nargs="+", default=["rules", "logreg", "tree", "mlp", "gru_s2"])
    a = p.parse_args()
    main(a.version, a.models)
