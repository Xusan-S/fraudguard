"""Automated QA pass over the app checklist (evaluation/APP_QA_CHECKLIST.md), through the real API.

    python -m simulator.generate          # data/v2, the app's demo clients come from it
    python -m tests.qa_app                # prints PASS / FAIL per check, for every model

Not a pytest file on purpose: it needs data/v2 and all model files (GRU needs torch).
Every check starts the app from scratch, so one check cannot break the next.
"""
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

MODELS = ["rules", "logreg", "tree", "mlp", "gru"]
results = []  # (check, model, ok, detail)


def check(name, model, ok, detail=""):
    results.append((name, model, bool(ok), detail))


def fresh(model=None):
    c = TestClient(create_app())
    c.__enter__()
    if model:
        assert c.post("/api/model", json={"name": model}).status_code == 200
    return c


def demo_client(c, persona="student"):
    clients = c.get("/api/options").json()["clients"]
    return next(x["user_id"] for x in clients if x["persona"] == persona)


def send(c, uid, **kw):
    return c.post("/api/transactions", json={"user_id": uid, **kw})


def bad_input_checks():
    c = fresh("logreg")
    uid = demo_client(c)
    cases = {
        "1 empty amount": {"txn_type": "card_payment", "merchant_category": "cafe"},
        "2 negative amount": {"txn_type": "card_payment", "merchant_category": "cafe", "amount": -500},
        "3 zero amount": {"txn_type": "card_payment", "merchant_category": "cafe", "amount": 0},
        "4 huge amount": {"txn_type": "card_payment", "merchant_category": "cafe", "amount": 1e15},
        "5 letters as amount": {"txn_type": "card_payment", "merchant_category": "cafe", "amount": "abc"},
        "5b amount below 1 UZS": {"txn_type": "card_payment", "merchant_category": "cafe", "amount": 0.001},
        "5c unknown operation type": {"txn_type": "steal", "amount": 100},
        "7 unknown recipient": {"txn_type": "p2p_transfer", "amount": 100, "recipient": "nobody_123"},
    }
    for name, body in cases.items():
        r = send(c, uid, **body)
        msg = r.json().get("error", "")
        check(name, "-", r.status_code in (400, 404, 422) and len(msg) > 5, f"HTTP {r.status_code}: {msg[:70]}")
    bal = c.get(f"/api/users/{uid}").json()["balance"]
    r = send(c, uid, txn_type="p2p_transfer", amount=bal + 1, recipient="new")
    check("6 more than the balance", "-", r.status_code >= 400 and "balance" in r.text.lower(),
          f"HTTP {r.status_code}: {r.json().get('error', '')[:70]}")
    r = c.get("/api/users/nobody")
    check("7b unknown client", "-", r.status_code == 404, f"HTTP {r.status_code}")
    r = c.post(f"/api/users/{uid}/clock", json={"hour": 25})
    check("7c clock hour 25", "-", r.status_code == 400, f"HTTP {r.status_code}")
    r = c.post("/api/model", json={"name": "superai"})
    check("13b unknown model", "-", r.status_code >= 400, f"HTTP {r.status_code}")
    r = c.post("/api/demo/replay/no_such_scheme")
    check("15b unknown attack scenario", "-", r.status_code == 404, f"HTTP {r.status_code}")
    check("server still alive after bad input", "-", c.get("/api/health").status_code == 200)


def rapid_clicks(model):
    c = fresh(model)
    uid = demo_client(c)
    c.post(f"/api/users/{uid}/clock", json={"hour": 13})
    start = c.get(f"/api/users/{uid}").json()["balance"]
    codes, paid = [], 0.0
    for _ in range(20):
        r = send(c, uid, txn_type="card_payment", merchant_category="groceries", amount=10000)
        codes.append(r.status_code)
        if r.status_code == 200 and r.json().get("decision") == "approved":
            paid += 10000
    end = c.get(f"/api/users/{uid}").json()["balance"]
    no_crash = all(code < 500 for code in codes)
    check("8 20 payments in a row", model, no_crash and abs(start - paid - end) < 1e-6,
          f"codes {sorted(set(codes))}, approved {paid / 10000:.0f}/20, balance {start:,.0f} -> {end:,.0f}")


def scenario_checks(model):
    c = fresh(model)
    uid = demo_client(c)
    c.post(f"/api/users/{uid}/clock", json={"hour": 13})
    r = send(c, uid, txn_type="card_payment", merchant_category="cafe", amount=30000)
    check("11 usual payment approved", model, r.status_code == 200 and r.json()["decision"] == "approved",
          f"{r.json().get('decision')} {r.json().get('score')}")

    c = fresh(model)
    uid = demo_client(c)
    bal = c.get(f"/api/users/{uid}").json()["balance"]
    c.post(f"/api/users/{uid}/clock", json={"hour": 3})
    r = send(c, uid, txn_type="p2p_transfer", amount=round(0.95 * bal), recipient="new", device="new",
             network="vpn", city="Moscow")
    j = r.json()
    check("12 stolen account blocked with reasons", model,
          j.get("decision") == "blocked" and len(j.get("reasons", [])) > 0,
          f"{j.get('decision')} {j.get('score')} | {'; '.join(j.get('reasons', [])[:2])}")
    after = c.get(f"/api/users/{uid}").json()["balance"]
    check("12b blocked money stays", model, abs(after - bal) < 1e-6, f"{bal:,.0f} -> {after:,.0f}")
    r = send(c, uid, txn_type="card_payment", merchant_category="cafe", amount=1000)
    check("16 frozen after a block", model, r.status_code == 423, f"HTTP {r.status_code}")
    r = c.post(f"/api/users/{uid}/not-me").json()
    check("16b 'not me' unfreezes, blocks the device", model, not r["frozen"] and r["blocked_device"],
          f"frozen={r['frozen']} device={r['blocked_device']}")
    r = c.post("/api/demo/reset", json={})
    check("17 reset demo", model, r.status_code == 200 and
          abs(c.get(f"/api/users/{uid}").json()["balance"] - bal) < 1e-6, f"HTTP {r.status_code}")

    c = fresh(model)
    uid = demo_client(c)
    c.post(f"/api/users/{uid}/clock", json={"hour": 13})
    r = send(c, uid, txn_type="card_payment", merchant_category="cafe", amount=40000, city="Samarkand")
    check("13 honest trip (payment in another city)", model, r.json().get("decision") == "approved",
          f"{r.json().get('decision')} {r.json().get('score')}")


def replay_checks(model):
    c = fresh(model)
    for s in c.get("/api/demo/scenarios").json():
        r = c.post(f"/api/demo/replay/{s['scenario']}")
        ok = r.status_code == 200
        j = r.json() if ok else {}
        steps = j.get("steps", [])
        decisions = [st.get("decision") for st in steps]
        first = decisions.index("blocked") if "blocked" in decisions else None
        # after the first block the fraudster cannot go on: nothing is approved later
        stopped = first is None or "approved" not in decisions[first + 1:]
        reasons = "; ".join(steps[first].get("reasons", [])[:2]) if first is not None else ""
        name = f"15 replay {s['scenario']}" + (" (new scheme)" if s.get("hidden_from_training") else "")
        caught = (f"caught at attack step {j['caught_at']} of {j['attack_steps']}" if j.get("caught_at")
                  else f"not caught ({j.get('attack_steps')} steps)")
        check(name, model, ok and len(steps) > 0 and stopped,
              f"{caught}, lost {j.get('money_lost', 0):,.0f}{' | ' + reasons if reasons else ''}")


def static_checks():
    c = fresh()
    described = {d["name"]: d for d in c.get("/api/models").json()}
    check("9 all models load from artifacts/ after a fresh start", "-",
          all(described[m]["available"] for m in MODELS),
          ", ".join(f"{m}:{'ok' if described[m]['available'] else described[m]['error']}" for m in MODELS))
    check("9b app starts with the final model", "-", c.get("/api/health").json().get("model") == "gru",
          str(c.get("/api/health").json()))
    page = Path("app/static/index.html").read_text()
    urls = sorted(set(re.findall(r"https?://[^\"'\s)]+", page)))
    check("18 works offline (no internet links in the page)", "-", not urls, ", ".join(urls) or "no external links")


def main():
    static_checks()
    bad_input_checks()
    for m in MODELS:
        scenario_checks(m)
        rapid_clicks(m)
        replay_checks(m)

    width = max(len(n) for n, *_ in results)
    failed = [r for r in results if not r[2]]
    for name, model, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {model:<6}  {detail}")
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
