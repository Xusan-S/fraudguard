"""In-memory state of the mini bank: demo clients, their history and new operations.

The app keeps ONLY the columns of features.build.INPUT_COLUMNS: labels (is_fraud, fraud_scenario,
attack_id, normal_anomaly) are used once at start-up to pick honest demo clients and then dropped,
so no model can ever see them through the app.
Nothing is written to disk: restarting the server brings the demo back to its start.
"""
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from features.build import CATEGORIES, INPUT_COLUMNS
from simulator.geo import CITY_INFO, NETWORKS

PAYMENT_TYPES = ["card_payment", "p2p_transfer", "cash_withdrawal"]  # what a client can do in the app
ONLINE_CATEGORIES = {"online_shop", "games", "taxi", "utilities"}    # paid in the app, not at a terminal
STEP = pd.Timedelta(minutes=2)       # the demo clock moves 2 minutes after every operation
MAX_AMOUNT = 1e12                    # UZS; anything bigger is a typo, not a payment
PERSONA_TITLES = {"student": "Student", "office_worker": "Office worker",
                  "pensioner": "Pensioner", "entrepreneur": "Entrepreneur"}


class BankError(Exception):
    """A request the bank refuses before any model sees it (bad input, not enough money)."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


class Client:
    """One demo client: history of operations, balance, demo clock and demo conditions."""

    def __init__(self, user_id, persona, history):
        self.user_id = user_id
        self.persona = persona
        self.history = history.sort_values("timestamp", kind="stable").reset_index(drop=True)
        self.activity = []  # operations made in the app (approved and blocked), newest last

        own = self.history[self.history["txn_type"] != "income"]
        self.home_city = own["city"].mode().iloc[0] if len(own) else "Tashkent"
        devices = own.loc[own["device_id"] != "none", "device_id"]
        self.own_device = devices.iloc[-1] if len(devices) else f"d{user_id}"
        self.new_device = f"dnew{user_id}"  # "log in from a new device" in the demo panel
        cards = own[own["txn_type"] == "card_payment"]
        self.merchants = {cat: g["recipient_id"].value_counts().index[0]
                          for cat, g in cards.groupby("merchant_category")}

        last = self.history["timestamp"].max() if len(self.history) else pd.Timestamp("2026-12-01")
        self.now = last.normalize() + pd.Timedelta(days=1, hours=14)  # next day, 14:00
        self._new_ids = 0

    def recipients(self, limit=6):
        """People this client has already sent money to, most frequent first."""
        p2p = self.history.loc[self.history["txn_type"] == "p2p_transfer", "recipient_id"]
        return p2p.value_counts().index[:limit].tolist()

    @property
    def balance(self):
        return float(self.history["balance_after"].iloc[-1]) if len(self.history) else 0.0

    def card_number(self):
        digits = "".join(ch for ch in self.user_id if ch.isdigit()).rjust(4, "0")[-4:]
        return f"8600 **** **** {digits}"

    def set_clock(self, hour=None, days=0):
        """Moves the demo clock forward only: features need operations in time order."""
        now = self.now + pd.Timedelta(days=days)
        if hour is not None:
            target = now.normalize() + pd.Timedelta(hours=hour)
            if target <= now:
                target += pd.Timedelta(days=1)
            now = target
        self.now = now

    def _fresh_id(self, prefix, taken):
        while True:
            self._new_ids += 1
            new_id = f"{prefix}{self._new_ids:04d}"
            if new_id not in taken:
                return new_id

    def build_txn(self, req):
        """Request from the page -> dict with INPUT_COLUMNS, exactly like a simulator row."""
        txn_type = req["txn_type"]
        if txn_type not in PAYMENT_TYPES:
            raise BankError(400, f"unknown operation type '{txn_type}'")
        amount = float(req["amount"])
        if not np.isfinite(amount) or amount <= 0:
            raise BankError(400, "amount must be a positive number")
        if amount > MAX_AMOUNT:
            raise BankError(400, "amount is too large")
        amount = round(amount, 2)
        if amount > self.balance:
            raise BankError(400, f"not enough money: balance is {self.balance:,.0f} UZS")

        city = req.get("city") or self.home_city
        if city not in CITY_INFO:
            raise BankError(400, f"unknown city '{city}'")
        network = req.get("network") or "mobile"
        if network not in NETWORKS:
            raise BankError(400, f"unknown network '{network}'")
        device = self.new_device if req.get("new_device") else self.own_device

        category, recipient = "none", "none"
        if txn_type == "p2p_transfer":
            recipient = (req.get("recipient") or "").strip()
            if recipient in ("", "new"):
                recipient = self._fresh_id("pnew", set(self.history["recipient_id"]))
            elif recipient not in set(self.recipients(limit=None)):
                raise BankError(404, f"recipient '{recipient}' not found (choose a known one or 'new')")
        elif txn_type == "card_payment":
            category = req.get("merchant_category") or ""
            if category not in CATEGORIES:
                raise BankError(400, f"unknown merchant category '{category}'")
            if req.get("new_merchant") or category not in self.merchants:
                recipient = self._fresh_id(f"m_{category}_new", set(self.history["recipient_id"]))
            else:
                recipient = self.merchants[category]
            if category not in ONLINE_CATEGORIES:
                network = "none"  # paid at a terminal
        else:  # cash_withdrawal at an ATM
            network = "none"

        return {"timestamp": self.now, "amount": amount, "txn_type": txn_type,
                "merchant_category": category, "recipient_id": recipient, "device_id": device,
                "city": city, "network": network, "balance_after": round(self.balance - amount, 2)}

    def commit(self, txn):
        """An approved operation becomes part of the history; a blocked one does not."""
        self.history = pd.concat([self.history, pd.DataFrame([txn])[INPUT_COLUMNS]], ignore_index=True)

    def summary(self):
        return {"user_id": self.user_id, "persona": self.persona,
                "name": f"{PERSONA_TITLES.get(self.persona, self.persona)} · {self.user_id}",
                "card": self.card_number(), "balance": self.balance}


class Bank:
    def __init__(self, clients):
        self.clients = {c.user_id: c for c in clients}
        self.lock = threading.Lock()  # 20 clicks in a row must not mix up one client's balance

    @classmethod
    def from_transactions(cls, txns, splits, personas, per_persona=1, min_ops=80, min_balance=1_500_000):
        """Demo clients: honest users from test_seen (no model was trained on them), one per persona.
        Preferred: home city Tashkent and enough money on the card for a convincing "theft"."""
        txns = txns[txns["user_id"].map(splits) == "test_seen"]
        attacked = set(txns.loc[txns["is_fraud"] == 1, "user_id"])
        honest = txns[~txns["user_id"].isin(attacked)]
        by_user = honest.groupby("user_id")
        info = pd.DataFrame({"n": by_user.size(), "balance": by_user["balance_after"].last(),
                             "city": by_user["city"].agg(lambda c: c.mode().iloc[0])})
        info["persona"] = info.index.map(lambda u: personas.get(u, "client"))
        info = info[(info["n"] >= min_ops) & (info["balance"] >= min_balance)]
        info = info.assign(away=info["city"] != "Tashkent").sort_values(["away", "n"], ascending=[True, False])
        chosen = info.groupby("persona", sort=False).head(per_persona)
        if chosen.empty:
            raise RuntimeError("no honest demo clients found in test_seen")
        # labels are dropped here: the app keeps only INPUT_COLUMNS
        clients = [Client(u, info.loc[u, "persona"], honest.loc[honest["user_id"] == u, INPUT_COLUMNS])
                   for u in sorted(chosen.index, key=lambda u: list(PERSONA_TITLES).index(info.loc[u, "persona"])
                                   if info.loc[u, "persona"] in PERSONA_TITLES else 99)]
        return cls(clients)

    @classmethod
    def from_folder(cls, folder="data/v2", **kwargs):
        folder = Path(folder)
        if not (folder / "transactions.parquet").exists():
            raise RuntimeError(f"{folder}/transactions.parquet not found. Generate the data first: "
                               "python -m simulator.generate")
        txns = pd.read_parquet(folder / "transactions.parquet")
        splits = json.loads((folder / "splits.json").read_text(encoding="utf-8"))
        meta = folder / "meta.json"
        personas = json.loads(meta.read_text(encoding="utf-8"))["personas"] if meta.exists() else {}
        return cls.from_transactions(txns, splits, personas, **kwargs)

    def client(self, user_id):
        if user_id not in self.clients:
            raise BankError(404, f"client '{user_id}' not found")
        return self.clients[user_id]
