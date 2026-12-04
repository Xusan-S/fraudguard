"""Checks that the simulator keeps contract 1 and 2 and does not break its own rules."""
import numpy as np
import pandas as pd
import pytest

from simulator.generate import CONTRACT_COLUMNS, generate, load_config

TXN_TYPES = {"card_payment", "p2p_transfer", "cash_withdrawal", "income"}
NETWORKS = {"mobile", "home_wifi", "public_wifi", "vpn", "datacenter", "none"}


def small_config(**changes):
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 120
    cfg["fraud"]["attacked_user_share"] = 0.5  # more attacks so every scenario shows up
    cfg.update(changes)
    return cfg


@pytest.fixture(scope="module")
def data():
    return generate(small_config())


def test_columns_follow_contract(data):
    df, _, _ = data
    assert list(df.columns[: len(CONTRACT_COLUMNS)]) == CONTRACT_COLUMNS
    assert set(df["txn_type"]) <= TXN_TYPES
    assert df["txn_id"].is_unique


def test_sorted_by_user_then_time(data):
    df, _, _ = data
    resorted = df.sort_values(["user_id", "timestamp"], kind="stable")
    assert (resorted["txn_id"].to_numpy() == df["txn_id"].to_numpy()).all()


def test_labels_agree(data):
    df, _, _ = data
    fraud = df["is_fraud"] == 1
    assert (fraud == (df["fraud_scenario"] != "none")).all()
    assert (fraud == (df["attack_id"] != -1)).all()
    # an operation is either fraud or a normal anomaly, never both
    assert not (fraud & (df["normal_anomaly"] != "none")).any()


def test_no_fraud_or_anomalies_in_warmup(data):
    df, _, _ = data
    cfg = small_config()
    warmup_end = pd.Timestamp(cfg["start_date"]) + pd.Timedelta(days=cfg["warmup_days"])
    early = df[df["timestamp"] < warmup_end]
    assert early["is_fraud"].sum() == 0
    assert (early["normal_anomaly"] == "none").all()


def test_splits_cover_users_and_hide_unseen_scenarios(data):
    df, splits, _ = data
    cfg = small_config()
    assert set(df["user_id"]) <= set(splits)
    assert set(splits.values()) == set(cfg["splits"])
    split = df["user_id"].map(splits)
    unseen = df["fraud_scenario"].isin(cfg["fraud"]["unseen_scenarios"])
    seen = df["fraud_scenario"].isin(cfg["fraud"]["seen_scenarios"])
    assert (split[unseen] == "test_unseen").all()
    assert (split[seen] != "test_unseen").all()
    assert set(df.loc[df["is_fraud"] == 1, "fraud_scenario"]) == set(cfg["fraud"]["scenarios"])


def test_balance_is_consistent(data):
    """balance_after of each operation = previous balance_after +/- amount, never below zero."""
    df, _, _ = data
    assert (df["amount"] > 0).all()
    assert (df["balance_after"] >= 0).all()
    sign = np.where(df["txn_type"] == "income", 1.0, -1.0)
    prev = df.groupby("user_id")["balance_after"].shift(1)
    expected = prev + sign * df["amount"]
    ok = expected.isna() | np.isclose(expected, df["balance_after"])
    assert ok.all()


def test_same_seed_same_data(data):
    df, _, _ = data
    df2, _, _ = generate(small_config())
    pd.testing.assert_frame_equal(df, df2)


def test_flag_turns_off_normal_anomalies_only(data):
    df, _, _ = data
    df_off, _, _ = generate(small_config(normal_anomalies=False))
    assert (df_off["normal_anomaly"] == "none").all()
    # the same attacks happen with and without anomalies
    attacks = lambda d: set(d.loc[d["is_fraud"] == 1, "attack_id"])
    assert attacks(df) == attacks(df_off)


def test_network_values(data):
    df, _, _ = data
    assert set(df["network"]) <= NETWORKS
    assert (df.loc[df["txn_type"].isin(["income", "cash_withdrawal"]), "network"] == "none").all()
    assert (df.loc[df["txn_type"] == "p2p_transfer", "network"] != "none").all()


def test_every_city_is_known(data):
    from simulator.geo import CITY_INFO
    df, _, _ = data
    assert set(df["city"]) <= set(CITY_INFO)


def test_datacenter_is_not_only_fraud():
    """Honest users must sometimes come from a datacenter too, otherwise net_datacenter = fraud."""
    cfg = small_config()
    cfg["normal_anomaly_probs"]["corporate_proxy"] = 0.5  # many proxy users so the check is stable
    df, _, _ = generate(cfg)
    dc = df[df["network"] == "datacenter"]
    honest = dc[dc["is_fraud"] == 0]
    assert len(honest) > 0
    # honest datacenter = proxy users; the first operations from their new phone / tablet keep the device label
    assert honest["normal_anomaly"].isin(["corporate_proxy", "new_device", "second_device", "borrowed_device"]).all()
    assert (honest["normal_anomaly"] == "corporate_proxy").mean() > 0.5
