import pandas as pd

from models.sequences import build_sequences


def make_df():
    return pd.DataFrame({
        "txn_id": ["a1", "a2", "a3", "b1", "b2"],
        "user_id": ["A", "A", "A", "B", "B"],
        "timestamp": pd.to_datetime([
            "2026-01-01 10:00", "2026-01-01 11:00", "2026-01-01 12:00",
            "2026-01-01 10:30", "2026-01-01 13:00",
        ]),
        "amount_feat": [1.0, 2.0, 3.0, 10.0, 20.0],
        "is_fraud": [0, 0, 1, 0, 0],
    })


def test_own_history_in_time_order():
    x, mask, y, ids = build_sequences(make_df(), ["amount_feat"], seq_len=4)
    row = list(ids).index("a3")
    assert x[row, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]
    assert mask[row].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert y[row] == 1


def test_no_other_users_and_no_future():
    x, mask, y, ids = build_sequences(make_df(), ["amount_feat"], seq_len=4)
    row = list(ids).index("b1")
    assert x[row, :, 0].tolist() == [10.0, 0.0, 0.0, 0.0]  # nothing from user A, nothing from b2


def test_window_keeps_only_last_operations():
    x, mask, y, ids = build_sequences(make_df(), ["amount_feat"], seq_len=2)
    row = list(ids).index("a3")
    assert x[row, :, 0].tolist() == [2.0, 3.0]


def test_income_stays_in_history_but_is_not_scored():
    df = make_df()
    df["txn_type"] = ["p2p_transfer", "income", "p2p_transfer", "p2p_transfer", "p2p_transfer"]
    x, mask, y, ids = build_sequences(
        df, ["amount_feat"], seq_len=4, score_mask=lambda d: d["txn_type"] != "income"
    )
    assert "a2" not in list(ids)                                # income gets no sequence
    row = list(ids).index("a3")
    assert x[row, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]        # but it is in a3's history
