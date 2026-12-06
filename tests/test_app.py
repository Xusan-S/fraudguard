"""The mini bank app: decisions, refused input, and that labels never reach a model."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.bank import Bank
from app.main import create_app
from app.registry import Registry
from features.build import INPUT_COLUMNS
from simulator.generate import LABEL_COLUMNS, generate, load_config


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 150
    txns, splits, personas = generate(cfg)
    bank = Bank.from_transactions(txns, splits, personas, min_ops=40, min_balance=300_000)
    rules = tmp_path_factory.mktemp("artifacts") / "rules.json"
    rules.write_text(json.dumps({"threshold": 0.5}))
    registry = Registry({"rules": ("models.rules", str(rules), "Rules")})
    with TestClient(create_app(bank, registry)) as c:
        yield c


def first_user(client):
    return client.get("/api/options").json()["clients"][0]


def test_labels_never_reach_the_app(client):
    bank = client.app.state.bank
    for c in bank.clients.values():
        assert list(c.history.columns) == INPUT_COLUMNS
        assert not set(c.history.columns) & set(LABEL_COLUMNS)


def test_usual_payment_is_approved_and_paid(client):
    u = first_user(client)
    before = client.get(f"/api/users/{u['user_id']}").json()["balance"]
    r = client.post("/api/transactions", json={"user_id": u["user_id"], "txn_type": "card_payment",
                                               "amount": 20000, "merchant_category": "groceries"})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "approved"
    assert 0 <= body["score"] <= 1 and isinstance(body["reasons"], list)
    assert body["balance"] == pytest.approx(before - 20000)


def test_obvious_theft_is_blocked_and_money_stays(client):
    u = first_user(client)
    uid = u["user_id"]
    client.post(f"/api/users/{uid}/clock", json={"hour": 3})
    before = client.get(f"/api/users/{uid}").json()["balance"]
    r = client.post("/api/transactions", json={
        "user_id": uid, "txn_type": "p2p_transfer", "amount": round(before * 0.95), "recipient": "new",
        "new_device": True, "network": "datacenter", "city": "Frankfurt"}).json()
    assert r["decision"] == "blocked"
    assert r["reasons"], "a blocked operation must say why"
    assert client.get(f"/api/users/{uid}").json()["balance"] == pytest.approx(before)


@pytest.mark.parametrize("change, status", [
    ({"amount": "abc"}, 400), ({"amount": -5}, 400), ({"amount": 0}, 400), ({"amount": 1e20}, 400),
    ({"amount": 0.001}, 400), ({"amount": 0.5}, 400),  # 0 after rounding, or less than 1 UZS
    ({"amount": 10 ** 11}, 400),                    # more than the balance
    ({"txn_type": "steal"}, 400), ({"user_id": "nobody"}, 404),
    ({"recipient": "p_does_not_exist"}, 404), ({"city": "Atlantis"}, 400), ({"network": "pigeon"}, 400),
])
def test_bad_input_gets_a_clear_error_and_server_keeps_working(client, change, status):
    u = first_user(client)
    body = {"user_id": u["user_id"], "txn_type": "p2p_transfer", "amount": 1000, "recipient": "new", **change}
    r = client.post("/api/transactions", json=body)
    assert r.status_code == status
    assert r.json()["error"]
    assert client.get("/api/health").json()["status"] == "ok"


def test_clock_only_moves_forward(client):
    uid = first_user(client)["user_id"]
    before = client.get(f"/api/users/{uid}").json()["now"]
    after = client.post(f"/api/users/{uid}/clock", json={"hour": 9}).json()["now"]
    assert after > before and after.endswith("09:00:00")
    assert client.post(f"/api/users/{uid}/clock", json={"hour": 25}).status_code == 400


def test_unknown_model_is_refused(client):
    assert client.post("/api/model", json={"name": "magic"}).status_code == 400
    assert client.get("/api/health").json()["model"] == "rules"


def theft(client, uid, share=0.95):
    client.post(f"/api/users/{uid}/clock", json={"hour": 3})
    balance = client.get(f"/api/users/{uid}").json()["balance"]
    return client.post("/api/transactions", json={
        "user_id": uid, "txn_type": "p2p_transfer", "amount": round(balance * share), "recipient": "new",
        "new_device": True, "network": "datacenter", "city": "Frankfurt"})


def test_after_a_block_retries_are_refused_until_the_client_confirms(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    assert theft(client, uid).json()["decision"] == "blocked"
    assert client.get(f"/api/users/{uid}").json()["frozen"]
    client.post(f"/api/users/{uid}/clock", json={"days": 1})  # waiting does not help
    retry = client.post("/api/transactions", json={"user_id": uid, "txn_type": "p2p_transfer",
                                                    "amount": 1000, "recipient": "new"})
    assert retry.status_code == 423 and retry.json()["error"]
    assert client.post(f"/api/users/{uid}/income", json={"kind": "salary", "amount": 1000}).status_code == 200
    client.post(f"/api/users/{uid}/confirm")
    assert not client.get(f"/api/users/{uid}").json()["frozen"]


def test_reset_brings_the_client_back(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    start = client.get(f"/api/users/{uid}").json()
    client.post("/api/transactions", json={"user_id": uid, "txn_type": "card_payment",
                                           "amount": 10000, "merchant_category": "cafe"})
    theft(client, uid)
    client.post("/api/demo/reset", json={})
    after = client.get(f"/api/users/{uid}").json()
    assert after["balance"] == start["balance"] and after["now"] == start["now"]
    assert not after["frozen"] and after["activity"] == []


def test_income_goes_to_history_and_is_not_scored(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    before = client.get(f"/api/users/{uid}").json()["balance"]
    r = client.post(f"/api/users/{uid}/income", json={"kind": "microloan", "amount": 5_000_000})
    assert r.status_code == 200 and r.json()["balance"] == pytest.approx(before + 5_000_000)
    last = client.app.state.bank.client(uid).history.iloc[-1]
    assert last["txn_type"] == "income" and last["merchant_category"] == "microloan"
    assert last["device_id"] == "none" and last["network"] == "none"
    for bad in [{"kind": "lottery", "amount": 5}, {"kind": "salary", "amount": "abc"}, {"kind": "salary", "amount": -1},
                {"kind": "salary", "amount": 0.001}]:
        assert client.post(f"/api/users/{uid}/income", json=bad).status_code == 400


def test_electronics_can_be_bought_online(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    body = {"user_id": uid, "txn_type": "card_payment", "amount": 1000, "merchant_category": "electronics",
            "network": "vpn"}
    assert client.post("/api/transactions", json=body).json()["network"] == "none"  # in a shop
    client.post(f"/api/users/{uid}/confirm")
    assert client.post("/api/transactions", json={**body, "online": True}).json()["network"] == "vpn"


def test_a_new_recipient_can_be_paid_again(client):
    """slow_drain: one new recipient, a transfer every day."""
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    first = client.post("/api/transactions", json={"user_id": uid, "txn_type": "p2p_transfer",
                                                    "amount": 1000, "recipient": "new"}).json()
    client.post(f"/api/users/{uid}/confirm")
    new_id = first["recipient_id"]
    assert first["decision"] == "approved"
    assert client.get(f"/api/users/{uid}").json()["recipients"][0] == new_id
    client.post(f"/api/users/{uid}/clock", json={"days": 1})
    again = client.post("/api/transactions", json={"user_id": uid, "txn_type": "p2p_transfer",
                                                    "amount": 1000, "recipient": new_id})
    assert again.status_code == 200 and again.json()["recipient_id"] == new_id


def test_confirm_makes_the_blocked_operation_once(client):
    """An honest client who confirms gets the operation done; without it every retry is blocked again."""
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    before = client.get(f"/api/users/{uid}").json()["balance"]
    blocked = theft(client, uid, share=0.5).json()
    assert blocked["decision"] == "blocked"
    r = client.post(f"/api/users/{uid}/confirm").json()
    assert not r["frozen"] and r["made"]["decision"] == "confirmed"
    assert r["made"]["amount"] == blocked["amount"] and r["made"]["recipient_id"] == blocked["recipient_id"]
    assert r["balance"] == pytest.approx(before - blocked["amount"])
    last = client.app.state.bank.client(uid).history.iloc[-1]
    assert last["amount"] == blocked["amount"] and last["timestamp"] > pd.Timestamp(blocked["timestamp"])
    again = client.post(f"/api/users/{uid}/confirm").json()  # nothing is waiting any more
    assert again["made"] is None and again["balance"] == pytest.approx(r["balance"])


def test_not_me_cancels_and_blocks_the_attackers_device(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    before = client.get(f"/api/users/{uid}").json()
    own = before["devices"][0]["id"]
    blocked = theft(client, uid).json()
    assert blocked["decision"] == "blocked" and blocked["new_device"] and blocked["device"] != own
    r = client.post(f"/api/users/{uid}/not-me").json()
    assert r["blocked_device"] == blocked["device"] and not r["frozen"]
    assert r["balance"] == pytest.approx(before["balance"])          # nothing was paid
    after = client.get(f"/api/users/{uid}").json()
    assert after["activity"][0]["decision"] == "reported"
    assert {"id": blocked["device"], "label": "blocked: client reported fraud", "blocked": True} in after["devices"]
    body = {"user_id": uid, "txn_type": "card_payment", "amount": 1000, "merchant_category": "groceries"}
    assert client.post("/api/transactions", json={**body, "device": blocked["device"]}).status_code == 403
    assert client.post("/api/transactions", json={**body, "device": "d_unknown"}).status_code == 404
    assert client.post("/api/transactions", json={**body, "device": own}).json()["decision"] == "approved"
    fresh = client.post("/api/transactions", json={**body, "device": "new"}).json()
    assert fresh.get("device") not in (own, blocked["device"])       # "new" is a fresh device every time
    client.post(f"/api/users/{uid}/confirm")
    assert client.post(f"/api/users/{uid}/not-me").status_code == 400  # nothing is waiting
    client.post("/api/demo/reset", json={"user_id": uid})
    assert not any(d["blocked"] for d in client.get(f"/api/users/{uid}").json()["devices"])


def test_a_device_added_in_the_app_can_be_chosen_again(client):
    uid = first_user(client)["user_id"]
    client.post("/api/demo/reset", json={"user_id": uid})
    body = {"user_id": uid, "txn_type": "card_payment", "amount": 1000, "merchant_category": "groceries"}
    first = client.post("/api/transactions", json={**body, "device": "new"}).json()
    client.post(f"/api/users/{uid}/confirm")
    again = client.post("/api/transactions", json={**body, "device": first["device"]}).json()
    assert again["device"] == first["device"]
    assert first["device"] in [d["id"] for d in client.get(f"/api/users/{uid}").json()["devices"]]


def test_attack_replay(client):
    scenarios = client.get("/api/demo/scenarios").json()
    assert scenarios, "the test data has attacked users in test_seen / test_unseen"
    name = scenarios[0]["scenario"]
    r = client.post(f"/api/demo/replay/{name}?victim=0")
    assert r.status_code == 200
    body = r.json()
    attack = [s for s in body["steps"] if s["attacker"] and s["txn_type"] != "income"]
    assert len(attack) == body["attack_steps"] > 0
    scored = [s for s in attack if s["decision"] in ("approved", "blocked")]
    if body["caught_at"] is None:
        assert all(s["decision"] == "approved" for s in attack)
    else:  # everything after the block is not attempted: the account is frozen
        assert scored[-1]["decision"] == "blocked" and len(scored) == body["caught_at"]
        assert all(s["decision"] == "not attempted" for s in attack[body["caught_at"]:])
        assert client.get(f"/api/users/{body['user_id']}").json()["frozen"]
    # the victim never carries labels into the app
    victim = client.app.state.bank.client(body["user_id"])
    assert list(victim.history.columns) == INPUT_COLUMNS
    assert client.post("/api/demo/replay/no_such_scenario").status_code == 404
    assert client.post(f"/api/demo/replay/{name}?victim=99").status_code == 400
