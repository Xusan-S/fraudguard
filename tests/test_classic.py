"""Checks for logistic regression and decision tree on fake data."""
import os

import pandas as pd
import pytest

from models import classic
from tests.fake_data import make_fake_dataset


def test_label_columns_in_features_are_refused(tmp_path):
    make_fake_dataset(tmp_path / "fake", n_users=100)
    f = pd.read_parquet(tmp_path / "fake" / "features.parquet")
    f["is_fraud"] = 0  # simulate a leakage mistake
    f.to_parquet(tmp_path / "fake" / "features.parquet", index=False)
    with pytest.raises(ValueError):
        classic.load_dataset("fake", str(tmp_path))


def test_train_save_load_gives_same_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # write artifacts/, predictions/, log only in a temp folder
    os.makedirs("experiments")
    make_fake_dataset("data/fake", n_users=300)
    best = classic.run("fake")

    for kind in ["logreg", "tree"]:
        assert os.path.exists(f"artifacts/{kind}.pkl")
        assert os.path.exists(f"predictions/{kind}_fake_test_unseen.csv")

    # The model loaded from disk (as the app does) gives the same score as offline
    loaded = classic.load("artifacts/logreg.pkl")
    feats = pd.read_parquet("data/fake/features.parquet")
    offline = best["logreg"][1].score_table(feats.head(5))
    row = feats.iloc[0].drop("txn_id").to_dict()
    assert loaded.score_features(row) == pytest.approx(offline[0])
    assert loaded.threshold is not None

    log = pd.read_csv("experiments/log.csv")
    assert len(log) == len(classic.settings())  # every run is logged


def test_model_saved_by_command_loads_in_another_program(tmp_path):
    """Exactly what happens in the project: train with `python -m models.classic`,
    then the app (a different program) loads artifacts/logreg.pkl."""
    import subprocess
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": repo}
    os.makedirs(tmp_path / "experiments")
    make_fake_dataset(tmp_path / "data" / "fake", n_users=200)
    subprocess.run([sys.executable, "-m", "models.classic", "--version", "fake"],
                   cwd=tmp_path, env=env, check=True, capture_output=True)
    check = ("from models.classic import load; m = load('artifacts/logreg.pkl'); "
             "print(type(m).__module__, m.threshold is not None)")
    out = subprocess.run([sys.executable, "-c", check], cwd=tmp_path, env=env,
                         check=True, capture_output=True, text=True).stdout
    assert out.split() == ["models.classic", "True"]


@pytest.mark.parametrize("change", [
    {"log_amount": "abc"},       # letters instead of a number
    {"log_amount": float("nan")},
    {"log_amount": None},
    {"log_amount": float("inf")},
])
def test_bad_feature_values_give_a_clear_error(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    os.makedirs("experiments")
    make_fake_dataset("data/fake", n_users=200)
    classic.run("fake")
    model = classic.load("artifacts/logreg.pkl")
    row = pd.read_parquet("data/fake/features.parquet").iloc[0].drop("txn_id").to_dict()
    model.score_features(row)  # the correct row works
    with pytest.raises(ValueError):
        model.score_features({**row, **change})
    with pytest.raises(ValueError):  # a missing feature
        model.score_features({k: v for k, v in row.items() if k != "log_amount"})


def test_running_twice_gives_unique_run_ids(tmp_path, monkeypatch):
    import time
    monkeypatch.chdir(tmp_path)
    os.makedirs("experiments")
    make_fake_dataset("data/fake", n_users=150)
    classic.run("fake")
    time.sleep(1.1)
    classic.run("fake")
    log = pd.read_csv("experiments/log.csv")
    assert len(log) == 2 * len(classic.settings())
    assert not log["run_id"].duplicated().any()
