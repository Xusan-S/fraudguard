# Simulator (owner: Andrey)

Synthetic users of a mini bank and their operations over 90 days, with 7 fraud scenarios.

```bash
python -m simulator.generate                        # final data -> data/v2/  (~485k operations, ~10 s)
python -m simulator.generate --n-users 200          # small data to test your code quickly
python -m simulator.generate --no-normal-anomalies --version v2_no_anomalies   # E2
python -m features.build --version v2               # features for that data
python -m simulator.check_difficulty --version v2   # is the data too easy?
```

All parameters and the seed are in `configs/simulator.yaml`. The same config gives the same data on every laptop.
Design, scenario sources and reasoning: `docs/data_design.md`.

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
| `merchant_category` | str | For `card_payment`: cafe, taxi, groceries, games, ... For `income`: salary, stipend, pension, family_transfer, business, microloan. Otherwise `none` |
| `recipient_id` | str | `p2p_transfer`: recipient account. `card_payment`: merchant id. Otherwise `none` |
| `device_id` | str | User's device. `none` for `income` (money comes in, not from the user's phone) |
| `city` | str | Where the bank sees the operation: by IP for app operations, by terminal for card / ATM. Can be abroad (VPN, trips, attackers). Coordinates: `simulator/geo.py` |
| `network` | str | App operations: `mobile`, `home_wifi`, `public_wifi`, `vpn`, `datacenter`. Card terminal, ATM, income: `none` |
| `balance_after` | float | Balance after the operation. Balance before = `balance_after` + amount (or - amount for income) |
| `is_fraud` | int | 0 / 1 |
| `fraud_scenario` | str | `none` or scenario name |
| `attack_id` | int | `-1` for honest operations. Unique across the whole dataset (one attack per attacked user) |
| `normal_anomaly` | str | `none` or the type of an honest but suspicious operation (see below) |

**Label columns, never use as features:** `LABEL_COLUMNS` in `simulator/generate.py` = `is_fraud`, `fraud_scenario`, `attack_id`, `normal_anomaly`.

## How it works

1. **Users.** 4 personas (student, office worker, pensioner, entrepreneur) with their own incomes, spending categories and active hours. Every user also differs from the persona median (activity and spending x lognormal), some are night owls. Each user has a home city, 1-2 devices, usual merchants, usual recipients and network habits (mobile / home Wi-Fi / public Wi-Fi).
2. **Normal behavior.** Every day: number of operations ~ Poisson, time inside active hours, amount ~ lognormal. 10% of payments go to other merchants and 5% of transfers to new people. Plus honest bursts: shopping sessions (3-6 purchases in 20-40 min) and paying friends back (2-4 transfers in 15 min). A payment bigger than the balance is declined and not saved.
3. **Warmup.** The first 30 days have no fraud and no anomalies: features use them as the user's "normal".
4. **Normal anomalies** (honest, but look like fraud), marked in `normal_anomaly`:

| Type | What happens | Looks like |
| --- | --- | --- |
| `travel` | 2-4 days in another city of Uzbekistan | new city |
| `travel_abroad` | 3-7 days in Istanbul / Dubai / Moscow / Almaty | new country |
| `vpn` | 25% of users send 10-40% of app operations through a VPN: the bank sees Frankfurt minutes after Tashkent | impossible travel, new network |
| `corporate_proxy` | 3% of users send 20-60% of app operations through a corporate proxy / cloud VPN (Tashkent or abroad) | datacenter IP |
| `big_purchase` | 30-70% of the balance on electronics | big share of balance |
| `large_new_recipient` | 20-50% of the balance to a new person (rent deposit, ...) | social engineering |
| `night_transfer` | transfer to a known person at 00-05 | night |
| `new_merchant` | first payment to an unknown merchant | novelty |
| `small_online_burst` | 3-6 small game / subscription payments within minutes | card testing |
| `borrowed_device` | one transfer from a friend's phone, half to a new person | new device + new recipient |
| `second_device` | tablet / web login used sometimes | new device |
| `new_device` | new phone for good (35% of users) | new device |
| `own_loan` | the client takes a micro-loan himself: 45% sends it within minutes to a known person (20% of them to a new one, e.g. a private seller), 30% pays in a shop within an hour, 25% buys something 3 h - 3 days later | loan in your name |

Turned off by `normal_anomalies: false` (experiment E2).

5. **Fraud.** 35% of users get one attack after warmup: one of 4 known scenarios, or, for users in `test_unseen`, one of the 3 hidden ones. Which scheme depends on the persona (`persona_weights` in the config): pensioners get more phone scams, students more trojans and card testing, entrepreneurs more investment scams and fake invoices. The fake loan of `loan_in_your_name` is an `income` row labelled as fraud; income is not scored, it only shows in the history.

| Scenario | In the data | Splits |
| --- | --- | --- |
| `ato_cashout` | Account takeover (e.g. APK trojan from Telegram). Way in: new device 40% / the victim's own phone via remote access 40% / "sleeper" device that appears days earlier with a tiny payment 20%. Network: VPN, datacenter abroad or mobile. When: 30% right after the salary / pension came in, 30% 10-40 min after the user's own operation (impossible travel when abroad), 40% random. Cash-out: 1-3 transfers of 50-98% of the balance to new recipients, or an expensive phone bought online (20%) | train, val, test_seen |
| `card_testing` | 2-10 payments of 3-50k UZS in new online shops from a new device (half within 10 min, half spread over 30-120 min), then a big electronics purchase (sometimes hours later) | train, val, test_seen |
| `sim_swap` | New device, 1-5 transfers to new recipients (40%: all to one account), 30% right after the salary came in, cash 1-6 h later, 60% in another city | train, val, test_seen |
| `loan_in_your_name` | With stolen data the attacker takes a micro-loan in the victim's name (`income`, `microloan`, also labelled as fraud); 5-30 min later 80-100% of it leaves in 1-3 transfers to new recipients, from a new device or the victim's phone via remote access | train, val, test_seen |
| `slow_drain` | Own device, one transfer a day of a usual size to ONE new recipient, 4-8 days | test_unseen only |
| `social_engineering` | The client is talked into paying himself: own device, daytime, home city. Variants: "safe account" call (1-2 transfers of 50-95% of the balance to one new recipient); "take a loan and send it to a safe account" (micro-loan, then sent out within minutes); entrepreneurs: fake supplier details (a usual supplier-size payment to a new account) | test_unseen only |
| `investment_scam` | Fake trader / pyramid: 4-7 transfers to ONE new recipient every 2-5 days, each 1.5-2.5x bigger than the previous one | test_unseen only |

## Is the data too easy? (`check_difficulty`, v2)

A quick logistic regression on all our features (not one of our 5 models):

| | PR-AUC | recall at FPR 1% |
| --- | --- | --- |
| test_seen | 0.907 | 0.96 |
| test_unseen | 0.088 | 0.14 (slow_drain 0.02, investment_scam 0.14, social_engineering 0.40) |

No single rule catches the known scenarios: "device younger than 1 day" PR-AUC 0.18, "sends > 50% of fresh income" 0.07, "impossible travel" 0.01, "3+ operations in 10 min" 0.02.
In the simple version v1 the same check gave 0.999 on test_seen (every attack came from a brand new device), which is why v2 adds honest look-alikes and masks the attacks.

**Honest loans are a hard case on purpose.** An honest client who spends a fresh loan at once looks like `loan_in_your_name`; the difference is where the money goes (known person, shop) and from which device / network. A linear model cannot combine these: logistic regression wrongly blocks 58% of honest "loan -> known person" transfers, gradient boosting only 17%. Honest "loan -> new person at once" stays hard for every model (in real life the bank would call the client).

**A hidden scheme that the models still catch.** The "take a loan and send it to a safe account" variant of `social_engineering` is never in training, yet models catch 92-100% of it: they learned "a fresh loan goes to a new person" from `loan_in_your_name` and transfer it, even though here the client uses his own phone. The plain "safe account" variant stays hard (logreg 21%, boosting 51%).
