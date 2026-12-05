"""Rules baseline and explain(): same numbers in the app and offline, sensible reasons per scheme."""
import numpy as np
import pandas as pd
import pytest

from features.build import INPUT_COLUMNS, build_features
from features.explain import MAX_REASONS, SIGNALS, explain, explain_features
from models.rules import RulesScorer, risk
from simulator.generate import generate, load_config


@pytest.fixture(scope="module")
def data():
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 150
    cfg["fraud"]["attacked_user_share"] = 0.6
    txns, _, _ = generate(cfg)
    feats = build_features(txns)
    return txns, feats


def _op(minutes, amount, txn_type="p2p_transfer", recipient="p1", device="d1", city="Tashkent",
        category="none", balance_after=1_000_000, network="mobile"):
    return {"timestamp": pd.Timestamp("2026-10-01 12:00") + pd.Timedelta(minutes=minutes),
            "amount": amount, "txn_type": txn_type, "merchant_category": category,
            "recipient_id": recipient, "device_id": device, "city": city,
            "network": network, "balance_after": balance_after}


def test_score_is_continuous_and_in_0_1(data):
    _, feats = data
    s = RulesScorer().score_features(feats)
    assert ((s >= 0) & (s <= 1)).all()
    assert len(np.unique(s.round(6))) > 500  # not a few fixed values (ties hurt the threshold)


def test_income_is_not_scored(data):
    txns, feats = data
    s = RulesScorer().score_features(feats)
    assert (s[(txns["txn_type"] == "income").to_numpy()] == 0).all()


def test_app_score_equals_offline_score(data):
    txns, feats = data
    offline = RulesScorer().score_features(feats)
    scorer = RulesScorer()
    rng = np.random.default_rng(0)
    for i in rng.choice(txns.index[txns["txn_type"] != "income"], size=40, replace=False):
        row = txns.loc[i]
        user = txns[txns["user_id"] == row["user_id"]]
        history = user.loc[:i].iloc[:-1]
        assert scorer.score(history, row[INPUT_COLUMNS].to_dict()) == pytest.approx(offline[i])


def test_fraud_scores_higher_than_honest(data):
    txns, feats = data
    s = RulesScorer().score_features(feats)
    out = (txns["txn_type"] != "income").to_numpy()
    assert s[out & (txns["is_fraud"] == 1).to_numpy()].mean() > 3 * s[out & (txns["is_fraud"] == 0).to_numpy()].mean()


def test_explain_gives_at_most_3_phrases(data):
    txns, feats = data
    for i in txns.index[txns["is_fraud"] == 1][:50]:
        reasons = explain_features(feats.loc[i].to_dict())
        assert len(reasons) <= MAX_REASONS
        assert all(isinstance(r, str) and r for r in reasons)


def test_card_testing_reason_is_the_burst_not_the_night():
    """Several tiny payments in new shops within minutes: the main reason must be the burst."""
    history = pd.DataFrame([_op(-60 * 24 * k, 50_000, txn_type="card_payment", category="cafe",
                                recipient="m_cafe_001", network="none") for k in range(30, 0, -1)])
    tests = [_op(m, 5_000, txn_type="card_payment", category="online_shop", recipient=f"m_online_shop_{m:03d}",
                 device="dX", network="datacenter", city="Frankfurt") for m in (0, 2, 4, 6)]
    history = pd.concat([history, pd.DataFrame(tests)], ignore_index=True)
    reasons = explain(history, _op(8, 5_000, txn_type="card_payment", category="online_shop",
                                   recipient="m_online_shop_099", device="dX", network="datacenter", city="Frankfurt"))
    assert "within 10 minutes" in reasons[0]


def test_takeover_mentions_new_device_and_new_recipient():
    history = pd.DataFrame([_op(-60 * 24 * k, 100_000, recipient="p1", balance_after=2_000_000) for k in range(20, 0, -1)])
    reasons = explain(history, _op(0, 1_800_000, recipient="p_mule", device="d_new", network="vpn",
                                   city="Frankfurt", balance_after=200_000))
    text = " | ".join(reasons)
    assert "new device" in text
    assert len(reasons) == 3


def test_ordinary_operation_has_no_reasons():
    history = pd.DataFrame([_op(-60 * 24 * k, 100_000, recipient="p1") for k in range(20, 0, -1)])
    assert explain(history, _op(0, 100_000, recipient="p1")) == []


def test_every_signal_has_a_phrase_and_weight():
    for name, (w, strength, phrase) in SIGNALS.items():
        assert 0 < w <= 1, name
        assert callable(strength) and callable(phrase), name
