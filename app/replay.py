"""Play a fraud scenario from the simulator, step by step, through the selected model.

For every scenario we take a few attacked users from test_seen / test_unseen (no model was trained
on them) and cut their history at the first fraud operation:
    - everything before the attack becomes the victim's history in the app;
    - every operation from the first to the last fraud operation is replayed in order.
The labels (is_fraud) are used only here, to know where the attack starts and which steps are the
attacker's. A model never sees them: it gets the same INPUT_COLUMNS as for any operation in the app.

During the replay the client's own operations (and income) just go into the history. The attacker's
operations are scored; the first block freezes the account and the attack stops there, exactly like
a fraudster stuck after a blocked transfer.
"""
import pandas as pd

from app.bank import STEP, Client
from features.build import INPUT_COLUMNS
from features.explain import explain

SCENARIOS = {  # name: (short description, hidden from training)
    "ato_cashout": ("Account takeover: new device or remote access, the balance goes to new recipients", False),
    "card_testing": ("Small test payments in new online shops, then a big electronics purchase", False),
    "sim_swap": ("New SIM and device, quick transfers to new people, cash in another city", False),
    "loan_in_your_name": ("A micro-loan taken with stolen data, sent out within minutes", False),
    "slow_drain": ("Own device, one usual-size transfer a day to ONE new recipient, for days", True),
    "social_engineering": ("The client is talked into sending money to a 'safe account'", True),
    "investment_scam": ("Payments to a fake investment platform, growing over days", True),
}


class Replay:
    def __init__(self, scenario, user_id, persona, before, steps):
        self.scenario, self.user_id, self.persona = scenario, user_id, persona
        self.before = before      # DataFrame with INPUT_COLUMNS: the history up to the attack
        self.steps = steps        # [(txn dict with INPUT_COLUMNS, True if the attacker made it)]


def find_replays(txns, splits, personas, per_scenario=3, min_history=60):
    """Up to `per_scenario` victims per scenario, from the test splits only.
    Longest attacks first: a slow_drain of 6 days shows more than one cut short by the end of the data."""
    split = txns["user_id"].map(splits)
    test = txns[split.isin(["test_seen", "test_unseen"])].sort_values(["user_id", "timestamp"], kind="stable")
    attacked = test[test["is_fraud"] == 1].groupby("fraud_scenario")["user_id"].unique()
    replays = {}
    for scenario, users in attacked.items():
        found = []
        for user_id in sorted(users):
            u = test[test["user_id"] == user_id].reset_index(drop=True)
            fraud = u.index[u["is_fraud"] == 1]
            first, last = fraud.min(), fraud.max()
            if first < min_history:
                continue
            window = u.loc[first:last]
            steps = [(row, bool(flag)) for row, flag in zip(window[INPUT_COLUMNS].to_dict("records"), window["is_fraud"])]
            n_attack = int(((window["is_fraud"] == 1) & (window["txn_type"] != "income")).sum())
            found.append((-n_attack, user_id, Replay(scenario, user_id, personas.get(user_id, "client"),
                                                     u.loc[:first - 1, INPUT_COLUMNS], steps)))
        if found:
            replays[scenario] = [r for _, _, r in sorted(found, key=lambda x: (x[0], x[1]))[:per_scenario]]
    return replays


def play(replay, scorer, model_name):
    """Runs the whole scenario on a fresh copy of the victim. Returns (client, result)."""
    client = Client(replay.user_id, replay.persona, replay.before)
    client.title = f"Victim of {replay.scenario.replace('_', ' ')}"
    rows, caught_at, lost, saved = [], None, 0.0, 0.0
    for txn, by_attacker in replay.steps:
        txn = {**txn, "timestamp": pd.Timestamp(txn["timestamp"])}
        base = {"timestamp": str(txn["timestamp"]), "txn_type": txn["txn_type"], "amount": txn["amount"],
                "recipient_id": txn["recipient_id"], "merchant_category": txn["merchant_category"],
                "city": txn["city"], "network": txn["network"], "device": txn["device_id"],
                "attacker": by_attacker}
        if caught_at is not None:  # the account is frozen: the fraudster cannot go on
            if by_attacker and txn["txn_type"] != "income":
                saved += txn["amount"]
                rows.append({**base, "decision": "not attempted"})
            continue
        # balance_after from the app's own balance, so the history stays consistent
        sign = 1 if txn["txn_type"] == "income" else -1
        txn["balance_after"] = round(client.balance + sign * txn["amount"], 2)
        if txn["txn_type"] == "income" or not by_attacker:
            client.commit(txn)  # income is not scored; the client's own operations are not the point here
            rows.append({**base, "decision": "received" if sign > 0 else "own operation"})
            continue
        score = float(scorer.score(client.history, txn))
        blocked = score > scorer.threshold
        row = {**base, "decision": "blocked" if blocked else "approved", "score": round(score, 4),
               "reasons": explain(client.history, txn)}
        if blocked:
            caught_at = sum(1 for r in rows if r["attacker"] and r["txn_type"] != "income") + 1
            client.frozen, client.pending = True, txn
            saved += txn["amount"]
        else:
            client.commit(txn)
            lost += txn["amount"]
        rows.append(row)
    client.activity = [{**r, "model": model_name} for r in rows]
    client.now = pd.Timestamp(replay.steps[-1][0]["timestamp"]) + STEP
    client._start = (replay.before.copy(), client.now)
    attack_steps = sum(1 for t, a in replay.steps if a and t["txn_type"] != "income")
    result = {"scenario": replay.scenario, "description": SCENARIOS.get(replay.scenario, ("", False))[0],
              "hidden_from_training": SCENARIOS.get(replay.scenario, ("", False))[1],
              "user_id": replay.user_id, "model": model_name, "threshold": round(float(scorer.threshold), 4),
              "steps": rows, "attack_steps": attack_steps, "caught_at": caught_at,
              "money_lost": round(lost, 2), "money_saved": round(saved, 2)}
    return client, result
