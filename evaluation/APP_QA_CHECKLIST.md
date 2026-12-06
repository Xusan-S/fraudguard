# App QA checklist

Owner: Aleksandrina. Run before every rehearsal: the automated part with `python -m tests.qa_app`
(needs `python -m simulator.generate` first; checks every model through the real API), the manual
part in the browser. Expected for every bad input: a clear error message, the server keeps working.

## Automated checks (`python -m tests.qa_app`, every model: rules, logreg, tree, mlp, gru)

| # | Check | Expected |
| --- | --- | --- |
| 1 | Empty amount | 400, "amount: Field required" |
| 2-3 | Negative / zero amount | 400 |
| 4 | Huge amount (1e15) | 400 |
| 5 | Letters instead of a number, amount below 1 UZS, unknown operation type | 400 with a clear message |
| 6 | More than the balance | 400, "not enough money: balance is ..." |
| 7 | Unknown recipient / client, clock hour 25, unknown model, unknown attack scenario | 400 / 404 |
| 8 | 20 payments in a row | no server error, balance = start minus approved payments exactly |
| 9 | Fresh start | all 5 models load from `artifacts/`, the app starts with GRU |
| 11 | Usual payment in a cafe | approved by every model |
| 12 | Stolen account: new device, 03:00, VPN, 95% to a new recipient | blocked with reasons by every model, money stays |
| 13 | Honest trip: payment in another city | approved by every model |
| 15 | "Play an attack" for all 7 schemes | runs on every model, nothing is approved after the first block |
| 16 | After a block | outgoing operations frozen (423); "it was not me" unfreezes and blocks the device |
| 17 | Reset demo | balance back to the start |
| 18 | Offline | the page has no internet links |

## Manual checks (browser, http://127.0.0.1:8000)

| # | Check | Expected |
| --- | --- | --- |
| M1 | Open the page | GRU selected at start |
| M2 | Change the client | card, balance and history change |
| M3 | Amount `abc` or empty | clear error message on the page |
| M4 | Student, cafe 30 000 | Approved (green) |
| M5 | New device, VPN, 03:00, 95% to a new recipient | Blocked (red) with reasons |
| M6 | Freeze panel, "It was NOT me" | panel appears; outgoing operations unfreeze |
| M7 | Reset demo | balance back |
| M8 | Play an attack `slow_drain`: GRU, then logistic regression | caught by GRU, not caught by logistic regression |
| M9 | Stop the server (Ctrl+C) and start again | page works again, models available |
| M10 | Wi-Fi off, reload | page works |

## Runs

| Date | Where | Result | Notes |
| --- | --- | --- | --- |
| 2026-12-06 | Automated, main `f4fa9bf`, Python 3.11 with the pinned versions | 92 / 92 passed | Rules block a series of 20 grocery payments from the 5th one (looks like a burst), then the account is frozen: do not do this on rules in the demo. |
| 2026-12-06 | Manual, MacBook Air (Aleksandrina), Python 3.11.9, `pip install -r requirements.txt` | M1-M10 passed | |

## Notes for the demo (from these runs)

- "Play an attack" on the new schemes is the clearest demo: for `slow_drain`, `social_engineering`
  and `investment_scam` (victim 0) logistic regression, tree and MLP do not catch the attack, GRU does
  (at the first step for `slow_drain` and `social_engineering`).
- The decision tree has ~20 distinct scores; an operation whose score equals the threshold is approved
  in the app (rule `score > threshold`). Example: 90% of the balance at 03:00 via a datacenter IP is
  approved by the tree, blocked by the other models. Do not show this on the tree.
- GRU blocks most transfers to a new recipient for some clients (demo pensioner and entrepreneur, any
  amount). The client can confirm "It was me" and the transfer is made. Show transfers on the student.
