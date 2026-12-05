"""Experiment E2: do we need honest "strange" operations in the training data?

Two copies of the same models (best settings from E3/E4):
  - trained on v2                 (honest travel, big purchases, new phones, VPN, ... are in train)
  - trained on v2_no_anomalies    (same users and fraud, but no honest anomalies at all)
Both are tested on the SAME real-world data: test of v2, where honest anomalies exist.

Two ways to choose the threshold (at most 1% of honest operations blocked):
  A. on v2 val for both models (evaluate.py): only the training data differs;
  B. on each model's OWN val, as it would really be set: a model built without
     anomalies is also tuned without them. Shows if the 1% promise holds in reality.

Run (after `python -m simulator.generate --no-normal-anomalies --version v2_no_anomalies`
and `python -m features.build --version v2_no_anomalies`):
    python -m evaluation.e2_anomalies
"""
import json
import os
from datetime import date, datetime

import pandas as pd

from evaluation.evaluate import block_prob, run as evaluate_run, threshold_at_fpr, tie_share_at
from models.classic import ClassicModel, append_log, load_dataset, make_estimator, prepare_X

TEST_VERSION = "v2"
TRAIN_VERSIONS = {"with": "v2", "without": "v2_no_anomalies"}
MODELS = {"logreg": 1.0, "tree": 8}  # best C / depth from E3 and E4, no class balancing
OUT_DIR = "evaluation/results/e2"


def main(data_dir="data", pred_dir="predictions", log_path="experiments/log.csv"):
    with open(os.path.join(data_dir, TRAIN_VERSIONS["with"], "splits.json")) as f:
        splits_with = json.load(f)
    with open(os.path.join(data_dir, TRAIN_VERSIONS["without"], "splits.json")) as f:
        splits_without = json.load(f)
    if splits_with != splits_without:
        raise ValueError("the two data versions must have the same split of users")

    test_df = load_dataset(TEST_VERSION, data_dir)
    test_parts = {s: test_df[test_df["split"] == s] for s in ["val", "test_seen", "test_unseen"]}
    os.makedirs(pred_dir, exist_ok=True)

    # honest anomaly type of every operation (a label: used only to count false blocks)
    txns = pd.read_parquet(os.path.join(data_dir, TEST_VERSION, "transactions.parquet"),
                           columns=["txn_id", "normal_anomaly"])
    test = pd.concat([test_parts["test_seen"], test_parts["test_unseen"]]).merge(txns, on="txn_id")
    y_test = test["is_fraud"].to_numpy()
    is_anomaly = (y_test == 0) & (test["normal_anomaly"] != "none").to_numpy()

    names, own = [], {}
    for kind, value in MODELS.items():
        for tag, train_version in TRAIN_VERSIONS.items():
            train = load_dataset(train_version, data_dir)
            train = train[train["split"] == "train"]
            X = prepare_X(train)
            est = make_estimator(kind, value, "none").fit(X, train["is_fraud"].to_numpy())
            model = ClassicModel(kind, est, X.columns)
            name = f"{kind}_e2_{tag}_anomalies"

            # B: threshold on the model's own val, then applied to the real v2 test
            all_train = load_dataset(train_version, data_dir)
            own_val = all_train[all_train["split"] == "val"]
            own_scores = model.score_table(own_val)
            thr = threshold_at_fpr(own_val["is_fraud"], own_scores)
            tie = tie_share_at(own_val["is_fraud"], own_scores, thr)  # same tie rule as evaluate.py
            blocked = block_prob(model.score_table(test), thr, tie)
            own[name] = {"own_thr_recall": float(blocked[y_test == 1].mean()),
                         "own_thr_fpr_honest": float(blocked[y_test == 0].mean()),
                         "own_thr_fpr_anomalies": float(blocked[is_anomaly].mean())}
            for split, part in test_parts.items():
                pd.DataFrame({"txn_id": part["txn_id"].to_numpy(),
                              "score": model.score_table(part)}).to_csv(
                    os.path.join(pred_dir, f"{name}_{TEST_VERSION}_{split}.csv"), index=False)
            names.append((name, kind, value, tag, train_version))

    main_table, _ = evaluate_run(TEST_VERSION, [n for n, *_ in names], data_dir, pred_dir, OUT_DIR)

    by_name = main_table.set_index("model")
    run_time = datetime.now().strftime("%H%M%S")  # unique run ids if the script is run again
    for i, (name, kind, value, tag, train_version) in enumerate(names, 1):
        r = by_name.loc[name]
        param = "C" if kind == "logreg" else "max_depth"
        append_log({
            "run_id": f"E2-{i:02d}-{kind}-{tag}-{date.today().isoformat()}-{run_time}",
            "date": date.today().isoformat(), "author": "Aleksandrina", "model": kind,
            "data_version": f"train={train_version};test={TEST_VERSION}", "features": "all",
            "params": f"{param}={value};balance=none",
            "pr_auc_seen": round(r["pr_auc_test_seen"], 4), "pr_auc_unseen": round(r["pr_auc_test_unseen"], 4),
            "recall_fpr1_seen": round(r["recall_fpr1_test_seen"], 4),
            "recall_fpr1_unseen": round(r["recall_fpr1_test_unseen"], 4),
            "notes": (f"E2; threshold on v2 val: fpr_normal_anomalies={r['fpr_normal_anomalies']:.4f}; "
                      f"threshold on own val: recall={own[name]['own_thr_recall']:.4f} "
                      f"fpr_honest={own[name]['own_thr_fpr_honest']:.4f} "
                      f"fpr_anomalies={own[name]['own_thr_fpr_anomalies']:.4f}"),
        }, log_path)

    summary = main_table[["model", "pr_auc_test_seen", "pr_auc_test_unseen", "recall_fpr1_test_seen",
                          "recall_fpr1_test_unseen", "fpr_normal_anomalies"]].copy()
    for col in ["own_thr_recall", "own_thr_fpr_honest", "own_thr_fpr_anomalies"]:
        summary[col] = summary["model"].map(lambda n: own[n][col])
    summary.to_csv(os.path.join(OUT_DIR, "e2_summary.csv"), index=False)
    print("\nE2 summary (all tested on v2 test). Columns own_thr_*: threshold set on the model's own val")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
