"""FraudGuard mini bank: FastAPI backend + one HTML page.

    uvicorn app.main:app            # from the repository root, then open http://127.0.0.1:8000

Every new operation goes through the selected model (contract 5) and through explain() for the reasons.
Models are only loaded from artifacts/, nothing is trained here.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.bank import EITHER_CATEGORIES, INCOME_KINDS, MAX_AMOUNT, STEP, Bank, BankError
from app.registry import ROOT, Registry
from app.replay import SCENARIOS, play
from features.build import CATEGORIES
from features.explain import explain
from simulator.geo import CITY_INFO, NETWORKS

STATIC = Path(__file__).resolve().parent / "static"
HISTORY_ON_PAGE = 15


class TxnRequest(BaseModel):
    user_id: str
    txn_type: Literal["card_payment", "p2p_transfer", "cash_withdrawal"]
    amount: float = Field(gt=0, le=MAX_AMOUNT, allow_inf_nan=False)
    recipient: Optional[str] = None          # p2p: known recipient id or "new"
    merchant_category: Optional[str] = None  # card payment
    new_merchant: bool = False
    online: bool = False                     # electronics: bought online (True) or in a shop
    device: Optional[str] = None             # demo panel: "own", "new" or a device id from the list
    new_device: bool = False                 # demo panel: "log in from a new device"
    city: Optional[str] = None               # demo panel: where the bank sees the operation
    network: Optional[str] = None            # demo panel: mobile, home_wifi, vpn, datacenter, ...


class ClockRequest(BaseModel):
    hour: Optional[int] = Field(default=None, ge=0, le=23)
    days: int = Field(default=0, ge=0, le=30)


class IncomeRequest(BaseModel):
    kind: str = "family_transfer"
    amount: float = Field(gt=0, le=MAX_AMOUNT, allow_inf_nan=False)


class ResetRequest(BaseModel):
    user_id: Optional[str] = None  # None: every demo client


class ModelRequest(BaseModel):
    name: str


def create_app(bank=None, registry=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.bank is None:
            data = os.environ.get("FRAUDGUARD_DATA", str(ROOT / "data" / "v2"))
            app.state.bank = Bank.from_folder(data)
        if app.state.registry is None:
            app.state.registry = Registry()
        yield

    app = FastAPI(title="FraudGuard mini bank", lifespan=lifespan)
    app.state.bank, app.state.registry = bank, registry

    @app.exception_handler(BankError)
    async def bank_error(request: Request, e: BankError):
        return JSONResponse(status_code=e.status, content={"error": e.message})

    @app.exception_handler(RequestValidationError)
    async def bad_input(request: Request, e: RequestValidationError):
        parts = []
        for err in e.errors():
            field = ".".join(str(x) for x in err["loc"] if x != "body") or "request"
            parts.append(f"{field}: {err['msg']}")
        return JSONResponse(status_code=400, content={"error": "; ".join(parts)})

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        name, _ = app.state.registry.get()
        return {"status": "ok", "model": name}

    @app.get("/api/options")
    def options():
        """Everything the page needs for its selects."""
        return {"categories": CATEGORIES, "cities": list(CITY_INFO), "networks": NETWORKS,
                "income_kinds": INCOME_KINDS, "either_categories": sorted(EITHER_CATEGORIES),
                "clients": [c.summary() for c in app.state.bank.clients.values()]}

    @app.get("/api/users/{user_id}")
    def user(user_id: str):
        c = app.state.bank.client(user_id)
        past = c.history.tail(HISTORY_ON_PAGE).iloc[::-1]
        history = [{"timestamp": str(r.timestamp), "txn_type": r.txn_type, "amount": r.amount,
                    "merchant_category": r.merchant_category, "recipient_id": r.recipient_id,
                    "city": r.city} for r in past.itertuples()]
        return {**c.summary(), "now": str(c.now), "home_city": c.home_city, "frozen": c.frozen,
                "devices": c.devices(),
                "recipients": c.recipients(), "merchants": c.merchants,
                "history": history, "activity": c.activity[::-1][:HISTORY_ON_PAGE]}

    @app.post("/api/users/{user_id}/clock")
    def clock(user_id: str, req: ClockRequest):
        c = app.state.bank.client(user_id)
        with app.state.bank.lock:
            c.set_clock(req.hour, req.days)
        return {"now": str(c.now)}

    @app.post("/api/users/{user_id}/income")
    def income(user_id: str, req: IncomeRequest):
        """Incoming money: not scored (team decision), but it stays in the history the models see."""
        c = app.state.bank.client(user_id)
        with app.state.bank.lock:
            txn = c.build_income(req.kind, req.amount)
            c.commit(txn)
            c.activity.append({"timestamp": str(txn["timestamp"]), "txn_type": "income", "amount": txn["amount"],
                               "recipient_id": "none", "merchant_category": req.kind, "city": txn["city"],
                               "network": "none", "new_device": False, "decision": "received"})
            c.now += STEP
        return {"balance": c.balance, "now": str(c.now)}

    @app.post("/api/users/{user_id}/confirm")
    def confirm(user_id: str):
        """The client confirms the blocked operation was really them (in a bank: a call to the client).
        The blocked operation is made, the account unfreezes. Without this an honest client would be
        blocked again on every retry: the model sees exactly the same operation."""
        c = app.state.bank.client(user_id)
        with app.state.bank.lock:
            made = c.confirm()
            record = None
            if made is not None:
                record = {"timestamp": str(made["timestamp"]), "txn_type": made["txn_type"],
                          "amount": made["amount"], "recipient_id": made["recipient_id"],
                          "merchant_category": made["merchant_category"], "city": made["city"],
                          "network": made["network"], "device": made["device_id"],
                          "new_device": made["device_id"] not in c.own_devices,
                          "decision": "confirmed", "reasons": []}
                c.activity.append(record)
                c.now += STEP
        return {"frozen": c.frozen, "made": record, "balance": c.balance, "now": str(c.now)}

    @app.post("/api/users/{user_id}/not-me")
    def not_me(user_id: str):
        """The client says the blocked operation was NOT them: cancelled for good, the device it came
        from is blocked (unless it is the client's own), outgoing operations unfreeze."""
        c = app.state.bank.client(user_id)
        with app.state.bank.lock:
            device = c.not_me()
        return {"frozen": c.frozen, "blocked_device": device, "balance": c.balance, "now": str(c.now)}

    @app.post("/api/demo/reset")
    def reset(req: ResetRequest):
        bank = app.state.bank
        with bank.lock:
            clients = [bank.client(req.user_id)] if req.user_id else bank.clients.values()
            for c in clients:
                c.reset()
        return {"reset": [c.user_id for c in clients]}

    @app.get("/api/demo/scenarios")
    def scenarios():
        bank = app.state.bank
        return [{"scenario": name, "description": SCENARIOS.get(name, ("", False))[0],
                 "hidden_from_training": SCENARIOS.get(name, ("", False))[1], "victims": len(found)}
                for name, found in sorted(bank.replays.items(),
                                          key=lambda kv: (SCENARIOS.get(kv[0], ("", True))[1], kv[0]))]

    @app.post("/api/demo/replay/{scenario}")
    def replay(scenario: str, victim: int = 0):
        """Plays the scenario on a fresh copy of the victim through the selected model.
        The victim appears in the client list, so the page can show the result and the history."""
        bank = app.state.bank
        found = bank.replays.get(scenario)
        if not found:
            raise BankError(404, f"no scenario '{scenario}' in the test data")
        if not 0 <= victim < len(found):
            raise BankError(400, f"victim must be 0..{len(found) - 1}")
        name, scorer = app.state.registry.get()
        with bank.lock:
            client, result = play(found[victim], scorer, name)
            bank.clients[client.user_id] = client
        return {**result, "client": client.summary()}

    @app.get("/api/models")
    def models():
        return app.state.registry.describe()

    @app.post("/api/model")
    def select_model(req: ModelRequest):
        try:
            app.state.registry.select(req.name)
        except KeyError as e:
            raise BankError(400, f"model '{req.name}' is not available: {e.args[0]}")
        return app.state.registry.describe()

    @app.post("/api/transactions")
    def new_transaction(req: TxnRequest):
        bank = app.state.bank
        c = bank.client(req.user_id)
        name, scorer = app.state.registry.get()
        with bank.lock:
            txn = c.build_txn(req.model_dump())
            score = float(scorer.score(c.history, txn))
            blocked = score > scorer.threshold
            reasons = explain(c.history, txn)
            record = {"timestamp": str(txn["timestamp"]), "txn_type": txn["txn_type"],
                      "amount": txn["amount"], "recipient_id": txn["recipient_id"],
                      "merchant_category": txn["merchant_category"], "city": txn["city"],
                      "network": txn["network"], "device": txn["device_id"],
                      "new_device": txn["device_id"] not in c.own_devices,
                      "decision": "blocked" if blocked else "approved", "score": round(score, 4),
                      "threshold": round(float(scorer.threshold), 4), "model": name, "reasons": reasons}
            if blocked:
                # Freeze until the client confirms. Otherwise a fraudster can simply retry later:
                # blocked attempts are not in the history, so the 1-hour windows empty and it passes.
                c.frozen, c.pending = True, txn
            else:
                c.commit(txn)
            c.activity.append(record)
            c.now += STEP
        return {**record, "balance": c.balance, "now": str(c.now), "frozen": c.frozen}

    return app


app = create_app()
