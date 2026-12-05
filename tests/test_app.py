"""The mini bank app: decisions, refused input, and that labels never reach a model."""
import json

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
