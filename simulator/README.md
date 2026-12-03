# Simulator (owner: Andrey)

Synthetic users of a mini bank and their operations over 90 days, with 5 fraud scenarios.

```bash
python -m simulator.generate                        # full data -> data/v1/  (~430k operations, ~7 s)
python -m simulator.generate --n-users 200          # small data to test your code quickly
python -m simulator.generate --no-normal-anomalies --version v1_no_anomalies   # E2
```

All parameters and the seed are in `configs/simulator.yaml`. The same config gives the same data on every laptop.

## Output: `data/<version>/`

| File | What |
| --- | --- |
| `transactions.parquet` | One row = one operation, sorted by `user_id`, `timestamp` (contract 1) |
| `splits.json` | `user_id` -> `train` / `val` / `test_seen` / `test_unseen` (contract 2). Take the split only from here |
| `meta.json` | Config used, persona of each user, counts |

## Columns of `transactions.parquet`

| Column | Type | Meaning |
| --- | --- | --- |
| `txn_id` | int | Unique, 1..N in sorted order |
| `user_id` | str | `u00000` ... |
| `timestamp` | datetime | Local time (Tashkent), from `start_date` for `days` days |
| `amount` | float | UZS, always positive. Direction is given by `txn_type` |
| `txn_type` | str | `card_payment`, `p2p_transfer`, `cash_withdrawal`, `income` |
| `merchant_category` | str | For `card_payment`: cafe, taxi, groceries, ... For `income`: salary, stipend, pension, family_transfer, business. Otherwise `none` |
| `recipient_id` | str | `p2p_transfer`: recipient account. `card_payment`: merchant id. Otherwise `none` |
| `device_id` | str | User's device. `none` for `income` (money comes in, not from the user's phone) |
| `city` | str | Where the operation happened |
| `balance_after` | float | Balance after the operation. Balance before = `balance_after` + amount (or - amount for income) |
| `is_fraud` | int | 0 / 1 |
| `fraud_scenario` | str | `none` or scenario name |
| `attack_id` | int | `-1` for honest operations. Unique across the whole dataset (one attack per attacked user), to count caught attacks |
| `normal_anomaly` | str | `none` or `travel`, `big_purchase`, `night_transfer`, `new_device`, `new_merchant`. For "FPR on normal anomalies", can be broken down by type |

**Label columns, never use as features:** `is_fraud`, `fraud_scenario`, `attack_id`, `normal_anomaly`.

## How it works

1. **Users.** 4 personas (student, office worker, pensioner, entrepreneur) with their own incomes, spending categories and active hours. Each user has a home city, 1-2 devices, 2-6 usual merchants per category and a circle of usual recipients.
2. **Normal behavior.** Every day: number of operations ~ Poisson, time inside the persona's active hours, amount ~ lognormal around the persona's median. 10% of payments go to other merchants and 5% of transfers to new people, so "new" alone is not fraud. A payment bigger than the balance is declined and not saved.
3. **Warmup.** The first 30 days have no fraud and no anomalies: features use them as the user's "normal".
4. **Normal anomalies** (honest but suspicious): trip to another city, big purchase (30-70% of the balance), night transfer to a known person, new phone, first payment to a new merchant. Turned off by `normal_anomalies: false` (experiment E2).
5. **Fraud.** 30% of users get one attack after warmup. Users in `test_unseen` only get the 2 hidden scenarios.

| Scenario | In the data | Splits |
| --- | --- | --- |
| `ato_cashout` | New device, 1-3 transfers of 60-98% of the balance to new recipients within an hour, 60% at night | train, val, test_seen |
| `card_testing` | 3-10 payments of 3-20k UZS in new online shops within 10 min from a new device, then a big electronics purchase | train, val, test_seen |
| `sim_swap` | New device, 2-5 fast transfers to new recipients, cash withdrawal in another city 1-6 h later | train, val, test_seen |
| `slow_drain` | Own device, one transfer a day of a usual size to ONE new recipient, 4-8 days | test_unseen only |
| `social_engineering` | Own device, daytime, home city, 1-2 transfers of 50-95% of the balance to one new recipient | test_unseen only |

Masking (so the task is not trivial): ATO is not always at night and not always the whole balance; card testing and ATO are sometimes from the home city.

## Sources for the fraud scenarios

TODO (Andrey): add links to the open sources (news, bank / regulator reports) each scenario is based on.

## Quick check on v1 (crude features + logreg, not our final models)

PR-AUC 0.49 on `test_seen`, 0.01 on `test_unseen` (recall at FPR 1%: ~0.85 on seen scenarios, ~0 on `slow_drain` and `social_engineering`). So the data is not too easy, and the hidden scenarios are really hard for single-operation models.
