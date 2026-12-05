"""Checks that evaluate.py counts correctly, on small examples we can verify by hand."""
import json

import numpy as np
import pandas as pd
import pytest

from evaluation.evaluate import (attack_stats, load_labels, load_predictions, pr_auc,
                                 rates_at_threshold, run, threshold_at_fpr, tie_share_at)
from tests.fake_data import make_fake_dataset


# ---------------------------------------------------------------- examples by hand

def test_recall_and_fpr_by_hand():
    # 2 fraud (A, B), 8 honest; threshold 0.5 -> A caught, B missed, C falsely blocked
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    score = [0.9, 0.3, 0.7, 0.1, 0.1, 0.2, 0.2, 0.3, 0.4, 0.1]
    recall, fpr = rates_at_threshold(y, score, 0.5)
    assert recall == 0.5
    assert fpr == 1 / 8


def test_pr_auc_by_hand():
    # Sorted by score: fraud (P=1, R=0.5), honest, fraud (P=2/3, R=1)
    # PR-AUC = 0.5 * 1 + 0.5 * 2/3 = 0.8333
    assert pr_auc(np.array([1, 0, 1, 0]), [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)


def test_threshold_by_hand():
    # 500 honest -> we may block 1% = 5. Honest scores 0.000..0.499, the 5 highest
    # are 0.495..0.499, so the threshold is the 6th highest = 0.494
    y = np.array([0] * 500)
    score = np.arange(500) / 1000
    thr = threshold_at_fpr(y, score)
    assert thr == pytest.approx(0.494)
    assert (score > thr).sum() == 5


def test_attack_caught_and_money_lost_by_hand():
    df = pd.DataFrame({
        "user_id": [7, 7, 7, 8, 8],
        "attack_id": [1, 1, 1, 2, 2],
        "timestamp": pd.to_datetime(["2026-01-01 01:00", "2026-01-01 01:05", "2026-01-01 01:10",
                                     "2026-01-02 01:00", "2026-01-02 01:05"]),
        "amount": [100, 200, 300, 50, 50],
        "is_fraud": [1, 1, 1, 1, 1],
        "score": [0.1, 0.9, 0.9,   # attack 1: blocked on the 2nd operation, 100 lost
                  0.1, 0.2],       # attack 2: never blocked, 100 lost
    })
    caught, lost, total = attack_stats(df, thr=0.5)
    assert caught == 0.5
    assert lost == 200 and total == 700


def test_attacks_of_different_users_with_same_number_are_not_merged():
    # Both users have "attack 1". Only user 1's attack is blocked -> 1 of 2 caught, not 1 of 1
    df = pd.DataFrame({
        "user_id": [1, 2], "attack_id": [1, 1], "amount": [10, 10], "is_fraud": [1, 1],
        "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]), "score": [0.9, 0.1],
    })
    caught, _, _ = attack_stats(df, thr=0.5)
    assert caught == 0.5


# ---------------------------------------------------------------- independent re-check

@pytest.mark.parametrize("seed", range(20))
def test_matches_simple_brute_force(seed):
    """Count the same things in the dumbest possible way and compare."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(300, 3000))
    y = (rng.random(n) < rng.uniform(0.005, 0.1)).astype(int)
    y[0] = 1  # at least one fraud
    score = np.round(rng.random(n), 2)  # rounding makes ties, the hard case

    thr = threshold_at_fpr(y, score)
    recall, fpr = rates_at_threshold(y, score, thr)

    # Brute force: count with plain loops
    blocked_honest = sum(1 for yi, si in zip(y, score) if yi == 0 and si > thr)
    caught_fraud = sum(1 for yi, si in zip(y, score) if yi == 1 and si > thr)
    n_honest, n_fraud = (y == 0).sum(), (y == 1).sum()
    assert fpr == pytest.approx(blocked_honest / n_honest)
    assert recall == pytest.approx(caught_fraud / n_fraud)
    assert fpr <= 0.01  # the 1% promise always holds on the data it was chosen on

    # No lower threshold keeps FPR <= 1% (we do not give away recall for nothing)
    lower = [s for s in sorted(set(score)) if s < thr]
    if lower:
        _, fpr_lower = rates_at_threshold(y, score, lower[-1])
        assert fpr_lower > 0.01


def test_perfect_model_gets_pr_auc_1_and_random_gets_about_fraud_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.02).astype(int)
    assert pr_auc(y, y.astype(float)) == pytest.approx(1.0)
    # A random model's PR-AUC is about the share of fraud (here 2%), not 0.5
    assert pr_auc(y, rng.random(len(y))) == pytest.approx(0.02, abs=0.01)


# ---------------------------------------------------------------- bad input

@pytest.mark.parametrize("bad", [
    pd.DataFrame({"txn_id": [1, 2], "score": [0.5, 1.7]}),          # score above 1
    pd.DataFrame({"txn_id": [1, 2], "score": [0.5, -0.1]}),         # score below 0
    pd.DataFrame({"txn_id": [1, 1], "score": [0.5, 0.5]}),          # same txn twice
    pd.DataFrame({"txn_id": [1, 2], "score": [0.5, None]}),         # empty score
    pd.DataFrame({"id": [1, 2], "prob": [0.5, 0.5]}),               # wrong column names
])
def test_bad_predictions_file_is_rejected(tmp_path, bad):
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_predictions(path)


def test_user_missing_in_splits_is_an_error(tmp_path):
    make_fake_dataset(tmp_path / "fake", n_users=50)
    splits = json.loads((tmp_path / "fake" / "splits.json").read_text())
    splits.pop(next(iter(splits)))  # forget one user
    (tmp_path / "fake" / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(ValueError):
        load_labels("fake", str(tmp_path))


def test_missing_score_for_some_operation_is_an_error(tmp_path):
    txns, _, split_of = make_fake_dataset(tmp_path / "data" / "fake", n_users=100)
    val_txn = txns.loc[(txns["user_id"].map(split_of) == "val")
                       & (txns["txn_type"] != "income"), "txn_id"].iloc[0]
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    for split in ["val", "test_seen", "test_unseen"]:
        kept = txns["txn_id"][txns["txn_id"] != val_txn]  # one val operation has no score
        pd.DataFrame({"txn_id": kept, "score": 0.5}).to_csv(
            pred_dir / f"m_fake_{split}.csv", index=False)
    with pytest.raises(ValueError):
        run("fake", ["m"], str(tmp_path / "data"), str(pred_dir), str(tmp_path / "res"))


def test_text_ids_with_leading_zeros_still_match(tmp_path):
    txns, _, _ = make_fake_dataset(tmp_path / "data" / "fake", n_users=100)
    txns["txn_id"] = txns["txn_id"].map(lambda i: f"{i:06d}")  # "000123"
    txns.to_parquet(tmp_path / "data" / "fake" / "transactions.parquet", index=False)
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    for split in ["val", "test_seen", "test_unseen"]:
        pd.DataFrame({"txn_id": txns["txn_id"], "score": 0.5}).to_csv(
            pred_dir / f"m_fake_{split}.csv", index=False)
    run("fake", ["m"], str(tmp_path / "data"), str(pred_dir), str(tmp_path / "res"))


# ---------------------------------------------------------------- whole run

def test_full_run_on_random_predictions(tmp_path):
    data_dir, pred_dir = tmp_path / "data", tmp_path / "predictions"
    txns, _, _ = make_fake_dataset(data_dir / "fake", n_users=2000)  # enough fraud to be stable
    pred_dir.mkdir()
    rng = np.random.default_rng(0)
    for split in ["val", "test_seen", "test_unseen"]:
        pd.DataFrame({"txn_id": txns["txn_id"], "score": rng.random(len(txns))}).to_csv(
            pred_dir / f"random_fake_{split}.csv", index=False)
    main, by_scenario = run("fake", ["random"], str(data_dir), str(pred_dir),
                            str(tmp_path / "results"))
    row = main.iloc[0]
    # Random scores: recall at 1% FPR must be small, around 1%
    assert row["recall_fpr1_test_seen"] < 0.1
    assert "fpr_normal_anomalies" in main.columns
    # Hidden scenarios appear only on test_unseen, known ones only on test_seen
    seen = {"ato_cashout", "card_testing", "sim_swap"}
    hidden = {"slow_drain", "social_engineering"}
    for split, scenario in by_scenario.columns:
        assert scenario in (seen if split == "test_seen" else hidden)


def test_income_is_not_scored(tmp_path):
    """Salary and pension are not checked by the model: no score needed, not in metrics."""
    txns, _, _ = make_fake_dataset(tmp_path / "data" / "fake", n_users=150)
    assert (txns["txn_type"] == "income").any()
    labels = load_labels("fake", str(tmp_path / "data"))
    assert not labels["txn_id"].isin(txns.loc[txns["txn_type"] == "income", "txn_id"].astype(str)).any()

    # Predictions WITHOUT income operations must be accepted
    outgoing = txns[txns["txn_type"] != "income"]
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    for split in ["val", "test_seen", "test_unseen"]:
        pd.DataFrame({"txn_id": outgoing["txn_id"], "score": 0.5}).to_csv(
            pred_dir / f"m_fake_{split}.csv", index=False)
    run("fake", ["m"], str(tmp_path / "data"), str(pred_dir), str(tmp_path / "res"))


def test_false_blocks_by_anomaly_type(tmp_path):
    txns, _, _ = make_fake_dataset(tmp_path / "data" / "fake", n_users=400)
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    # On val all scores are tiny and different (no ties) -> threshold just below 0.001.
    # On test the model gives 1 to every "travel" operation and 0 to the rest
    # -> all travel blocked, nothing else
    tiny = np.linspace(0.0001, 0.001, len(txns))
    pd.DataFrame({"txn_id": txns["txn_id"], "score": tiny}).to_csv(
        pred_dir / "m_fake_val.csv", index=False)
    score = (txns["normal_anomaly"] == "travel").astype(float)
    for split in ["test_seen", "test_unseen"]:
        pd.DataFrame({"txn_id": txns["txn_id"], "score": score}).to_csv(
            pred_dir / f"m_fake_{split}.csv", index=False)
    from evaluation.evaluate import evaluate_model
    labels = load_labels("fake", str(tmp_path / "data"))
    _, _, anomaly_rows = evaluate_model(labels, "m", "fake", str(pred_dir))
    by_type = {r["normal_anomaly"]: r["fpr"] for r in anomaly_rows}
    assert by_type["travel"] == 1.0
    assert by_type["big_purchase"] == 0.0


def test_honest_operations_with_attack_id_minus_1_are_not_attacks():
    df = pd.DataFrame({
        "user_id": [1, 1, 2], "attack_id": [-1, -1, 5], "amount": [10, 10, 10],
        "is_fraud": [0, 0, 1], "score": [0.9, 0.9, 0.1],
        "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    })
    caught, _, _ = attack_stats(df, thr=0.5)
    assert caught == 0.0  # one real attack, not caught; honest -1 rows are ignored


# ---------------------------------------------------------------- ties at the threshold

def test_ties_are_split_to_get_exactly_1_percent_by_hand():
    # 1000 honest: 5 at 0.9, 100 at 0.5, 895 at 0.1. Budget: 1% = 10 operations.
    # Threshold = 0.5. 5 are above it, so 5 more of the 100 tied ones are blocked:
    # tie_share = 5 / 100 = 0.05
    y = np.array([0] * 1000 + [1] * 20)
    score = np.array([0.9] * 5 + [0.5] * 100 + [0.1] * 895 + [0.9] * 10 + [0.5] * 10)
    thr = threshold_at_fpr(y, score)
    share = tie_share_at(y, score, thr)
    assert thr == 0.5 and share == pytest.approx(0.05)
    recall, fpr = rates_at_threshold(y, score, thr, share)
    assert fpr == pytest.approx(0.01)
    assert recall == pytest.approx((10 + 0.05 * 10) / 20)
    # strict rule (as in the app): only above the threshold
    recall_s, fpr_s = rates_at_threshold(y, score, thr)
    assert fpr_s == pytest.approx(0.005) and recall_s == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(10))
def test_ties_give_exactly_1_percent_on_val_for_a_tree_like_model(seed):
    """Few distinct scores, like a decision tree: FPR on val must be exactly 1%."""
    rng = np.random.default_rng(seed)
    y = (rng.random(20000) < 0.01).astype(int)
    score = np.round(rng.random(20000) * (1 + y), 1) / 2  # only ~20 distinct values
    thr = threshold_at_fpr(y, score)
    share = tie_share_at(y, score, thr)
    _, fpr = rates_at_threshold(y, score, thr, share)
    assert fpr == pytest.approx(0.01, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_without_ties_nothing_changes(seed):
    """Continuous scores (logreg, GRU): the tie rule changes nothing."""
    rng = np.random.default_rng(seed)
    y = (rng.random(5000) < 0.02).astype(int)
    score = rng.random(5000)
    thr = threshold_at_fpr(y, score)
    share = tie_share_at(y, score, thr)
    assert rates_at_threshold(y, score, thr, share)[0] == pytest.approx(
        rates_at_threshold(y, score, thr)[0], abs=1 / (y == 1).sum())


def test_attack_with_ties_by_hand():
    # One attack, two operations, both exactly at the threshold, tie_share 0.5.
    # P(caught) = 1 - 0.5 * 0.5 = 0.75.
    # Lost: 1st 100 if it passed (0.5), 2nd 100 if both passed (0.25) -> 75
    df = pd.DataFrame({
        "user_id": [1, 1], "attack_id": [1, 1], "amount": [100, 100], "is_fraud": [1, 1],
        "timestamp": pd.to_datetime(["2026-01-01 01:00", "2026-01-01 01:05"]), "score": [0.5, 0.5],
    })
    caught, lost, total = attack_stats(df, thr=0.5, tie_share=0.5)
    assert caught == pytest.approx(0.75)
    assert lost == pytest.approx(75) and total == 200
