# Features (owner: Andrey)

```bash
python -m features.build --version v2     # data/v2/transactions.parquet -> data/v2/features.parquet (~30 s, 51 features)
```

`features.parquet` = `txn_id` + the columns in `FEATURE_COLUMNS` (contract 3), one row per operation, same order as `transactions.parquet`. Income rows are included (they are not scored, but they are in the history).

**In the app** (contract 5): `compute_features(history, txn)` from `features/build.py`.
`history` = DataFrame of the user's earlier operations in the `transactions.parquet` format; `txn` = dict with the columns `timestamp, amount, txn_type, merchant_category, recipient_id, device_id, city, network, balance_after` (`balance_after` = current balance minus the amount). It gives exactly the same numbers as training (`tests/test_features.py` checks this).

## How it works

`UserState` remembers the user's past: known recipients, merchants, devices, cities, networks, the outgoing operations of the last 30 days and the incoming money of the last 24 hours. Operations are replayed in time order, and the features of an operation are computed **before** it is added to the state, so a feature only sees strictly earlier operations. Income changes the balance and the incomes window, but not the user's habits.

## Features

| Group | Columns |
| --- | --- |
| Operation | `log_amount`, `is_card_payment`, `is_p2p_transfer`, `is_cash_withdrawal`, `is_income`, `cat_<category>` (11), `hour`, `day_of_week`, `is_night` (00-05) |
| Novelty | `p2p_recipient_is_new` (transfers only), `merchant_is_new` (card payments only), `device_is_new`, `city_is_new` (the very first operation is never "new") |
| Network and geography | `net_mobile`, `net_home_wifi`, `net_public_wifi`, `net_vpn`, `net_datacenter`, `network_is_new`, `is_foreign`, `country_is_new`, `km_from_prev` (from the previous outgoing operation), `log_speed_kmh`, `impossible_travel` (> 900 km/h over > 300 km) |
| Deviation from normal | `amount_vs_median_30d`, `share_of_balance` (of the balance before), `hour_usual_share` (share of the last 30 days' operations at this hour +-1), `hour_is_unusual` (< 5%, needs 10+ past operations) |
| Velocity (past operations only) | `n_txn_10min`, `n_txn_1h`, `log_sum_1h`, `n_txn_24h`, `log_sum_24h`, `share_out_24h` (money out in 24 h incl. this one / balance), `log_minutes_since_prev`, `n_new_recipients_24h`, `device_age_days`, `n_txn_30d` |
| Incoming money | `log_income_1h`, `log_income_24h`, `amount_vs_income_24h` (is this operation sending out money that just came in, e.g. a loan?) |

Labels (`LABEL_COLUMNS` in `simulator/generate.py`) never get in: the state only receives the input columns.

## Tests (`tests/test_features.py`)

- **No leak:** features of an operation are the same with the full history and with the history cut right after it.
- **App = training:** `compute_features` gives exactly what `build_features` gave.
- No label columns, no NaN / inf, small examples checked by hand.

## Explanations: `explain(history, txn)` (`features/explain.py`)

Up to 3 short reasons why an operation is unusual for this client, for the app (contract 5):

```python
from features.explain import explain
explain(history, txn)   # ["operation from a new device", "5 new recipients in the last 24 hours", ...]; [] if nothing stands out
```

`SIGNALS` in `features/explain.py` is one list of signals (new device, burst of operations, big share of the balance,
impossible travel, server / VPN, money sent right after it came in, ...). Each has a strength 0..1 computed from the
features, a weight and a phrase. The **same list** is the rules baseline (`models/rules.py`), so an explanation always
names what the rules looked at. It explains what is unusual compared with the client's own past, not why the GRU
gave its score. `tests/test_rules.py` checks, for example, that card testing is explained by the burst of payments.
