"""Features: no look into the future, same numbers offline and in the app, no labels inside."""
import numpy as np
import pandas as pd
import pytest

from features.build import FEATURE_COLUMNS, INPUT_COLUMNS, build_features, compute_features
from simulator.generate import LABEL_COLUMNS, generate, load_config


@pytest.fixture(scope="module")
def data():
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 60
    cfg["fraud"]["attacked_user_share"] = 0.5
    txns, _, _ = generate(cfg)
    return txns, build_features(txns)


def sample_ops(txns, n=150, seed=0):
    rng = np.random.default_rng(seed)
    fraud = txns.index[txns["is_fraud"] == 1].to_numpy()
    honest = rng.choice(txns.index[txns["is_fraud"] == 0].to_numpy(), size=n, replace=False)
    return np.concatenate([rng.choice(fraud, size=min(n, len(fraud)), replace=False), honest])


def test_one_row_per_operation_and_no_labels(data):
    txns, feats = data
    assert list(feats.columns) == ["txn_id"] + FEATURE_COLUMNS
    assert (feats["txn_id"].to_numpy() == txns["txn_id"].to_numpy()).all()
    assert not set(feats.columns) & set(LABEL_COLUMNS)
    assert not set(INPUT_COLUMNS) & set(LABEL_COLUMNS)
    assert np.isfinite(feats[FEATURE_COLUMNS].to_numpy(float)).all()


def test_no_leak_from_the_future(data):
    """Features of an operation must be the same with the full history and with the
    history cut right after this operation. If not, the feature sees the future."""
    txns, feats = data
    full = feats.set_index("txn_id")
    for i in sample_ops(txns):
        row = txns.loc[i]
        user = txns[txns["user_id"] == row["user_id"]]
        cut = user[user["timestamp"] <= row["timestamp"]]
        cut = cut.loc[: i]  # same timestamp: keep only operations up to this one
        got = build_features(cut).set_index("txn_id").loc[row["txn_id"]]
        pd.testing.assert_series_equal(got, full.loc[row["txn_id"]], check_names=False)


def test_app_gives_the_same_features_as_training(data):
    """compute_features (app) must give exactly what build_features (training) gave."""
    txns, feats = data
    full = feats.set_index("txn_id")
    for i in sample_ops(txns, n=80, seed=1):
        row = txns.loc[i]
        user = txns[txns["user_id"] == row["user_id"]]
        history = user.loc[: i].iloc[:-1]                    # everything before this operation
        txn = row[INPUT_COLUMNS].to_dict()                   # the app does not know the labels
        got = pd.Series(compute_features(history, txn))[FEATURE_COLUMNS]
        expected = full.loc[row["txn_id"], FEATURE_COLUMNS]
        assert np.allclose(got.to_numpy(float), expected.to_numpy(float)), row["txn_id"]


def _op(minutes, amount, txn_type="p2p_transfer", recipient="p1", device="d1", city="Tashkent",
        category="none", balance_after=1_000_000, network="mobile"):
    return {"timestamp": pd.Timestamp("2026-10-01 12:00") + pd.Timedelta(minutes=minutes),
            "amount": amount, "txn_type": txn_type, "merchant_category": category,
            "recipient_id": recipient, "device_id": device, "city": city,
            "network": network, "balance_after": balance_after}


def test_small_example_by_hand():
    history = pd.DataFrame([
        _op(0, 100_000, recipient="p1", balance_after=900_000),
        _op(30, 100_000, recipient="p1", balance_after=800_000),
        _op(55, 50_000, txn_type="card_payment", category="cafe", recipient="m_cafe_001",
            balance_after=750_000, network="none"),
    ])
    # 5 min later: 600k to a NEW person from a NEW phone in a NEW city
    f = compute_features(history, _op(60, 600_000, recipient="p9", device="d2", city="Bukhara",
                                      balance_after=150_000))
    assert f["p2p_recipient_is_new"] == 1
    assert f["merchant_is_new"] == 0          # it is a transfer, not a card payment
    assert f["device_is_new"] == 1 and f["city_is_new"] == 1
    assert f["n_txn_10min"] == 1              # the cafe payment 5 min ago
    assert f["n_txn_1h"] == 3                 # 0, 30 and 55 min are all within the last hour
    assert f["amount_vs_median_30d"] == pytest.approx(6.0)   # 600k / median(100k, 100k, 50k)
    assert f["share_of_balance"] == pytest.approx(0.8)       # 600k of 750k
    assert f["device_age_days"] == 0.0
    # the same transfer to the known person p1 from the known phone is not "new"
    g = compute_features(history, _op(60, 600_000, recipient="p1", balance_after=150_000))
    assert g["p2p_recipient_is_new"] == 0 and g["device_is_new"] == 0


def test_first_operation_has_no_novelty():
    f = compute_features(None, _op(0, 100_000, balance_after=900_000))
    assert f["device_is_new"] == 0 and f["city_is_new"] == 0
    assert f["share_of_balance"] == pytest.approx(0.1)
    assert f["amount_vs_median_30d"] == 1.0


def test_income_does_not_count_as_spending():
    history = pd.DataFrame([_op(0, 5_000_000, txn_type="income", recipient="none", device="none",
                                category="salary", balance_after=6_000_000, network="none")])
    f = compute_features(history, _op(10, 100_000, balance_after=5_900_000))
    assert f["n_txn_1h"] == 0 and f["n_txn_30d"] == 0
    assert f["share_of_balance"] == pytest.approx(100_000 / 6_000_000)


def test_impossible_travel_and_vpn():
    """Tashkent, then Frankfurt 20 minutes later through a VPN: about 4,900 km in 20 min."""
    history = pd.DataFrame([_op(0, 100_000, balance_after=900_000)])
    f = compute_features(history, _op(20, 100_000, city="Frankfurt", network="vpn", balance_after=800_000))
    assert f["impossible_travel"] == 1 and f["is_foreign"] == 1 and f["country_is_new"] == 1
    assert f["net_vpn"] == 1 and f["network_is_new"] == 1
    assert 4500 < f["km_from_prev"] < 5300
    # Tashkent -> Samarkand (~270 km) in 4 hours is a normal trip
    g = compute_features(history, _op(240, 100_000, city="Samarkand", balance_after=800_000))
    assert g["impossible_travel"] == 0 and g["is_foreign"] == 0 and g["network_is_new"] == 0


def test_money_sent_right_after_it_came_in():
    """A 5M loan arrives, 10 min later 4.5M leaves: the operation sends out 90% of fresh income."""
    history = pd.DataFrame([_op(0, 5_000_000, txn_type="income", recipient="none", device="none",
                                category="microloan", balance_after=5_200_000, network="none")])
    f = compute_features(history, _op(10, 4_500_000, recipient="p7", balance_after=700_000))
    assert f["amount_vs_income_24h"] == pytest.approx(0.9)
    assert f["log_income_1h"] > 15  # log(1 + 5,000,000)
