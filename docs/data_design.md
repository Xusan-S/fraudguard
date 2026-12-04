# Data design (owner: Andrey)

Why the data looks the way it does, where the fraud scenarios come from, and how we checked that the data is not too easy. Implementation: `simulator/`, numbers: `simulator/README.md`.

## Principle

Every signal that gives fraud away must sometimes appear in honest behavior, and fraudsters must sometimes hide it. Otherwise a model only learns one flag (e.g. "new device") and every model scores about 0.99, which is the main risk named in the project plan.

The simple version v1 had exactly this problem: every attack came from a brand new device, and a logistic regression on our features got PR-AUC 0.999 on `test_seen`. In a one-off check on v1, removing the device features dropped it to 0.94 and removing device + velocity features to 0.76. So v2 adds honest look-alikes for these signals and masks the attacks.

## Fraud scenarios and sources

| Scenario | Real-world basis | Source |
| --- | --- | --- |
| `ato_cashout` | Malicious APK files sent through Telegram steal SMS codes and card data; money is moved out, sometimes by buying expensive phones and reselling them. The Central Bank of Uzbekistan reports that almost half of card fraud cases in 2026 involve malware on smartphones | [kun.uz, 2025-11-19](https://kun.uz/en/news/2025/11/19/cybersecurity-experts-warn-of-rising-fraud-linked-to-apk-files-on-telegram), [qalampir.uz, 2025-07-15](https://qalampir.uz/en/news/bank-kartalaridan-k-ariyb-1-mlrd-sum-ugirlagan-zhinoiy-guru%D2%B3-k-ulga-tushdi-121549), [spot.uz, Nukus case](https://www.spot.uz/oz/2026/11/19/nukus-apk/), [softprom, CBU 2026 figures](https://softprom.com/card-money-stolen-via-malicious-apks-what-the-bank-sees-and-when-behavioral-anti-fraud-is-needed), [Infosecurity: SMS stealer, 100k devices in Uzbekistan](https://www.infosecurity-magazine.com/news/android-sms-stealer-100000/) |
| `card_testing` | Stolen card details are checked with small online payments before a big purchase | common card-not-present fraud pattern |
| `sim_swap` | The attacker gets the victim's number on a new SIM, receives the SMS codes on his own device | common account takeover pattern |
| `social_engineering` | Calls "from the bank" / "from the Central Bank" that talk people into acting themselves; variant where the victim is told to take a loan and move it to a "safe account"; for entrepreneurs, fake supplier bank details (invoice and mandate scam, a UK Finance APP type) | [CBU Cardblock analysis: 611 phone fraud cases](https://cbu.uz/en/press_center/releases/4911207/), [anhor.uz: calls from fake operators, then fake Central Bank messages in Telegram](https://anhor.uz/news/cbank/) |
| `investment_scam` | Financial pyramids and fake traders; investment scams are a separate type of authorised push payment fraud | [CBU Cardblock analysis: 1,086 pyramid cases, fake trading offers](https://cbu.uz/en/press_center/releases/4911207/), [UK Finance Annual Fraud Report 2023 (APP scam types)](https://www.ukfinance.org.uk/system/files/2023-05/Annual%20Fraud%20Report%202023_0.pdf) |
| `loan_in_your_name` | Loans taken out in other people's names are a separate category in the Central Bank's Cardblock analysis | [CBU Cardblock analysis](https://cbu.uz/en/press_center/releases/4911207/); the minutes-later cash-out is our own design |
| `slow_drain` | Small regular transfers below rule thresholds | our own scenario, designed to need the history |

Authorised scams (the client pays himself) are hard for controls built for unauthorised activity: [UK Finance, 2026](https://www.ukfinance.org.uk/news-and-insight/blog/uk-finance-fraud-report-adapting-next-phase-fraud-and-scams). That is why `social_engineering` and `investment_scam` are hidden in `test_unseen`.

## When and whom attackers hit

- Trojans see the SMS about incoming money, so 30% of `ato_cashout` and `sim_swap` attacks start 0-3 h after the salary / pension came in. Honest look-alike: people pay bills and help family right after payday.
- The scheme depends on the persona (`persona_weights`): pensioners get more phone scams, students more trojans and card testing, entrepreneurs more investment scams and fake invoices. These weights are our assumption, not measured data.

## Network and impossible travel

Impossible travel = two operations from places too far apart for the time between them. It is a known risk signal, but VPNs and proxies also cause it, so it is not proof on its own ([Persona](https://withpersona.com/identity-glossary/impossible-travel), [Transmit Security](https://transmitsecurity.com/glossary/ip-intelligence), [WorkOS](https://workos.com/blog/impossible-trave)). In our data:

- the attacker in `ato_cashout` often connects through a VPN or a datacenter abroad, sometimes minutes after the user's own operation in Uzbekistan;
- 25% of honest users use a VPN for part of their app operations (`normal_anomaly = vpn`), which gives honest impossible travel from the same device;
- honest trips abroad give a new country at a normal speed.

## Honest look-alikes

| Fraud signal | Honest look-alike |
| --- | --- |
| New device | new phone (35% of users), tablet / web login, friend's phone |
| New device + new recipient | friend's phone used to pay a seller |
| Several operations within minutes | shopping sessions, paying friends back, game / subscription payments |
| Big share of the balance to a new person | rent deposit or a private purchase |
| Foreign IP, impossible travel | VPN users |
| Datacenter IP | corporate proxy / cloud VPN users (`corporate_proxy`) |
| New device + VPN / datacenter | VPN and proxy users keep it on with a new phone, a tablet or a friend's phone |
| Electronics bought online through VPN / datacenter | VPN and proxy users buying gadgets online (half of honest electronics purchases are online) |
| New country | trips abroad (incl. Urumqi, where traders go for goods) |
| Night | night owls, night transfer to a relative |
| Big money in, then out | the client takes a micro-loan himself and spends it, often within minutes: sends it to family or pays in a shop (`own_loan`) |

## Check (`python -m simulator.check_difficulty --version v2`)

Logistic regression: PR-AUC 0.836 on `test_seen`, 0.103 on `test_unseen`; gradient boosting: 0.913 and 0.075. The hidden "loan to a safe account" variant is still caught (92-100%) because it looks like the known `loan_in_your_name`; the plain "safe account" call is not. No single rule catches the known scenarios ("device younger than 1 day": PR-AUC 0.18). A leak scan (values, pairs and 3-way combinations) finds no shortcut; the only near-pure combinations are "new device + server abroad + new recipient", which is what an account takeover is. Five leaks found during development are listed with their fixes in `simulator/README.md`. All numbers: `python -m simulator.check_difficulty --version v2 --boosting`.

## Limitations (for the Challenges slide)

- Honest client who sends a fresh loan to a new person at once is almost indistinguishable from `loan_in_your_name` done through remote access. Linear models also mix up "loan -> known person" with fraud; non-linear ones separate it much better.

- Shared mule accounts (one fraudster account receiving from many victims) are not modelled: catching them needs features over all users, while our features use one user's history, like the app. Next step.
- Synthetic data: models may learn our generator. Mitigation: honest look-alikes, masking, scenarios hidden from training, per-user variation.
- Amounts and frequencies are plausible guesses, not fitted to real bank data. Next step: compare with PaySim / Kaggle Credit Card Fraud (EDA).
- The phone call in `social_engineering` and the persuasion in `investment_scam` are not in the data, only their result.


All links were opened and checked against what this document says on 2026-12-04.
