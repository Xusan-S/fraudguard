"""Final report on fake data: table, markdown and the three charts are produced."""
import os

import numpy as np
import pandas as pd

from evaluation import report
from tests.fake_data import make_fake_dataset


def test_report_on_fake_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    txns, _, _ = make_fake_dataset("data/fake", n_users=400)
    os.makedirs("predictions")
    rng = np.random.default_rng(0)
    for name, noise in [("good", 0.3), ("weak", 1.0)]:
        score = np.clip(txns["is_fraud"] * 0.7 + rng.random(len(txns)) * noise, 0, 1)
        for split in ["val", "test_seen", "test_unseen"]:
            pd.DataFrame({"txn_id": txns["txn_id"], "score": score}).to_csv(
                f"predictions/{name}_fake_{split}.csv", index=False)

    table = report.main("fake", ["good:Good model", "weak"])

    assert list(table["model"]) == ["Baseline: always honest", "Good model", "weak"]
    assert table.loc[table["model"] == "Good model", "selected"].item() == "yes"  # best val PR-AUC
    for f in ["comparison_fake.csv", "comparison_fake.md", "pr_auc_fake.png",
              "recall_by_scenario_fake.png", "false_blocks_fake.png"]:
        assert os.path.getsize(f"evaluation/results/final/{f}") > 0, f
