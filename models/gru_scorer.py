"""Using a trained GRU in the app (contract 5).

    scorer = GRUScorer("artifacts/gru.pt")       # load once, when the app starts
    p = scorer.score(history, txn)               # probability that txn is fraud, 0..1
    blocked = p > scorer.threshold               # threshold chosen on val (at most 1% honest blocked)

history: DataFrame of the user's earlier operations (transactions.parquet format), the WHOLE history,
         because features like "is this recipient new" need all of it.
txn:     dict with the columns of features.build.INPUT_COLUMNS; balance_after = balance minus the amount.
No training happens here: the model only reads its saved weights.
"""
import numpy as np
import torch

from features.build import INPUT_COLUMNS, UserState
from models.gru import GRUFraudModel


class GRUScorer:
    def __init__(self, path="artifacts/gru.pt"):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # our own file
        self.feature_cols = ckpt["feature_cols"]
        self.seq_len = ckpt["seq_len"]
        self.threshold = ckpt["threshold"]
        # The same scaling as in training (mean and std of TRAIN users)
        self.mean = np.array([ckpt["mean"][c] for c in self.feature_cols], dtype=np.float32)
        self.std = np.array([ckpt["std"][c] for c in self.feature_cols], dtype=np.float32)
        self.model = GRUFraudModel(len(self.feature_cols), ckpt["hidden"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def _feature_rows(self, history, txn):
        """Features of the last seq_len operations, the new one last.
        Replays the history exactly like features.build.build_features does in training."""
        state = UserState()
        rows = []
        if history is not None and len(history):
            for op in history.sort_values("timestamp", kind="stable")[INPUT_COLUMNS].to_dict("records"):
                rows.append(state.features(op))
                state.update(op)
        rows.append(state.features({c: txn[c] for c in INPUT_COLUMNS}))
        return rows[-self.seq_len:]

    @torch.no_grad()
    def score(self, history, txn):
        rows = self._feature_rows(history, txn)
        x = np.array([[r[c] for c in self.feature_cols] for r in rows], dtype=np.float32)
        x = (x - self.mean) / self.std
        x = torch.from_numpy(x).unsqueeze(0)  # (1 user, steps, features); no padding needed
        return float(torch.sigmoid(self.model(x)).item())


def load(path="artifacts/gru.pt"):
    """Contract 5: every model has load(path) -> object with .score(history, txn)."""
    return GRUScorer(path)


if __name__ == "__main__":
    # Quick check on real data: python -m models.gru_scorer [artifacts/gru.pt]
    import json
    import sys

    import pandas as pd

    path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/gru.pt"
    scorer = load(path)
    txns = pd.read_parquet("data/v2/transactions.parquet")
    splits = json.load(open("data/v2/splits.json"))
    txns = txns[txns["user_id"].map(splits) == "test_seen"]
    print(f"{path}: threshold {scorer.threshold:.3f}\n")

    for scenario in ["ato_cashout", "card_testing", "none"]:
        if scenario == "none":
            user = txns.loc[txns["is_fraud"] == 0, "user_id"].iloc[0]
        else:
            user = txns.loc[txns["fraud_scenario"] == scenario, "user_id"].iloc[0]
        u = txns[txns["user_id"] == user].sort_values("timestamp", kind="stable").reset_index(drop=True)
        rows = u.index[u["is_fraud"] == 1].tolist() or list(range(len(u) - 3, len(u)))
        print(f"user {user}, scenario: {scenario}")
        for k in rows[:6]:
            op = u.iloc[k]
            if op["txn_type"] == "income":
                continue
            p = scorer.score(u.iloc[:k], op.to_dict())
            mark = "BLOCK" if p > scorer.threshold else "ok   "
            print(f"  {mark}  p={p:.3f}  {op['timestamp']}  {op['txn_type']:13s} {op['amount']:>12,.0f}  fraud={op['is_fraud']}")
        print()
