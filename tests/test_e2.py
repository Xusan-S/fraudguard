"""Experiment E2 on fake data: runs end to end, logs 4 runs, never touches the main table."""
import os
import shutil

import pandas as pd

from evaluation import e2_anomalies
from tests.fake_data import make_fake_dataset


def test_e2_runs_and_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("experiments")
    make_fake_dataset("data/with", n_users=300)
    shutil.copytree("data/with", "data/without")
    t = pd.read_parquet("data/without/transactions.parquet")
    t["normal_anomaly"] = "none"  # same users and fraud, no honest anomalies marked
    t.to_parquet("data/without/transactions.parquet", index=False)
    monkeypatch.setattr(e2_anomalies, "TEST_VERSION", "with")
    monkeypatch.setattr(e2_anomalies, "TRAIN_VERSIONS", {"with": "with", "without": "without"})

    e2_anomalies.main()
    log = pd.read_csv("experiments/log.csv")
    assert len(log) == 4 and log["run_id"].str.startswith("E2-").all()
    assert os.path.exists("evaluation/results/e2/e2_summary.csv")
    assert not os.path.exists("evaluation/results/main_with.csv")  # main table is not touched


def test_e2_refuses_different_splits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_fake_dataset("data/with", n_users=100, seed=0)
    make_fake_dataset("data/without", n_users=100, seed=1)  # a different split of users
    monkeypatch.setattr(e2_anomalies, "TRAIN_VERSIONS", {"with": "with", "without": "without"})
    import pytest
    with pytest.raises(ValueError):
        e2_anomalies.main()
