"""Training of the GRU fraud model.

Overfit check on fake data (if the model cannot learn 10 examples by heart, there is a bug):
    python -m models.train_gru --overfit

Real training on the simulator data:
    python -m models.train_gru --version v2 --features all   # all 51 features
    python -m models.train_gru --version v2 --features raw   # only facts about each operation (experiment E7)
    python -m models.train_gru --version v2 --seed 1         # same model, other random start -> gru_s1
    python -m models.train_gru --version v2 --shuffle-labels # leakage check -> gru_shuffled (val PR-AUC must drop to the fraud share)

Saves:
    artifacts/<name>.pt                                  model + everything the app needs to use it
    predictions/<name>_<version>_<split>.csv             txn_id, score for val, test_seen, test_unseen
    experiments/log.csv                                  one new row
"""
import argparse
import csv
import json
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from models.gru import GRUFraudModel
from models.sequences import build_sequences, fit_scaler

SPLITS = ["train", "val", "test_seen", "test_unseen"]
TEST_SPLITS = ["val", "test_seen", "test_unseen"]


# ------------------------------------------------------------------ one training step

def train_step(model, optimizer, loss_fn, x, mask, y):
    """One step of training. Every neural network is trained with these 5 lines."""
    model.train()
    optimizer.zero_grad()      # 1. forget the gradients from the previous step
    logits = model(x, mask)    # 2. forward: what the model predicts now
    loss = loss_fn(logits, y)  # 3. loss: how wrong the predictions are
    loss.backward()            # 4. backward: gradient for every weight
    optimizer.step()           # 5. move every weight a little against its gradient
    return loss.item()


# ------------------------------------------------------------------ overfit check

def make_fake_batch(batch=10, seq_len=20, n_features=12, seed=0):
    """Random sequences of different lengths, padded with zeros. Labels are half 0, half 1."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, seq_len, n_features, generator=g)
    lengths = torch.randint(5, seq_len + 1, (batch,), generator=g)
    mask = (torch.arange(seq_len).unsqueeze(0) < lengths.unsqueeze(1)).float()
    x = x * mask.unsqueeze(2)  # padding steps are zeros
    y = torch.tensor([0.0, 1.0] * (batch // 2))
    return x, mask, y


def overfit_check(steps=300):
    torch.manual_seed(0)
    x, mask, y = make_fake_batch()
    model = GRUFraudModel(input_size=x.shape[2], hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy in one, numerically stable

    for step in range(steps + 1):
        loss = train_step(model, optimizer, loss_fn, x, mask, y)
        if step % 50 == 0:
            print(f"step {step:3d}   loss {loss:.4f}")

    with torch.no_grad():
        probs = torch.sigmoid(model(x, mask))
    print("labels:     ", [int(v) for v in y.tolist()])
    print("predictions:", [round(p, 2) for p in probs.tolist()])
    print("OK: the model can learn, the code works" if loss < 0.05 else "WARNING: loss did not drop, look for a bug")


# ------------------------------------------------------------------ data

def raw_feature_columns(all_cols):
    """Experiment E7: only facts about the operation itself, no history-based features.
    The GRU has to learn the user's habits from the sequence on its own."""
    extra = {"log_amount", "hour", "day_of_week", "log_minutes_since_prev"}
    return [c for c in all_cols if c in extra or c.startswith(("is_", "cat_", "net_"))]


def load_data(version, data_dir="data"):
    from features.build import FEATURE_COLUMNS
    from simulator.generate import LABEL_COLUMNS

    folder = os.path.join(data_dir, version)
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"))
    feats = pd.read_parquet(os.path.join(folder, "features.parquet"))
    with open(os.path.join(folder, "splits.json")) as f:
        splits = json.load(f)

    df = txns.merge(feats, on="txn_id", how="left", validate="one_to_one")
    df["split"] = df["user_id"].astype(str).map(splits)
    assert not set(LABEL_COLUMNS) & set(FEATURE_COLUMNS), "a label column is in the features!"
    return df, list(FEATURE_COLUMNS)


def is_scored(d):
    """Income stays in the history but is not scored (team decision)."""
    return d["txn_type"] != "income"


# ------------------------------------------------------------------ metrics (same rule as evaluate.py)

def threshold_at_fpr(y, score, max_fpr=0.01):
    honest = np.sort(score[y == 0])[::-1]
    return float(honest[min(int(max_fpr * len(honest)), len(honest) - 1)])


def recall_at(y, score, thr):
    return float((score[y == 1] > thr).mean()) if (y == 1).any() else float("nan")


@torch.no_grad()
def predict(model, x, mask, device, batch_size=2048):
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size].to(device), mask[i:i + batch_size].to(device))
        out.append(torch.sigmoid(logits).cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ real training

def train_real(version, feature_set, seq_len, hidden, epochs, batch_size, lr, patience, device_name,
               seed=0, shuffle_labels=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_name)
    name = "gru" if feature_set == "all" else "gru_raw"
    if seed != 0:
        name += f"_s{seed}"          # other runs do not overwrite the main model
    if shuffle_labels:
        name += "_shuffled"

    print(f"Loading data/{version} ...")
    df, all_cols = load_data(version)
    cols = all_cols if feature_set == "all" else raw_feature_columns(all_cols)
    print(f"{len(cols)} features per operation, history of {seq_len} operations")

    # Scaler: mean and std from TRAIN users only, then the same numbers for every split
    mean, std = fit_scaler(df[df["split"] == "train"], cols)

    data = {}
    for split in SPLITS:
        part = df[df["split"] == split]
        x, mask, y, ids = build_sequences(part, cols, seq_len, mean, std, score_mask=is_scored)
        data[split] = (x, mask, y, ids)
        print(f"  {split:12s} {len(y):>8,} sequences, fraud share {y.mean().item():.3%}")

    x_tr, m_tr, y_tr, _ = data["train"]
    if shuffle_labels:
        # Leakage check: labels are shuffled, so there is nothing real to learn.
        # If val PR-AUC still ends up high, information leaks from somewhere else.
        y_tr = y_tr[torch.randperm(len(y_tr))]
        print("LABELS SHUFFLED: val PR-AUC should stay near the fraud share (~0.006)")
    n_pos = y_tr.sum().item()
    pos_weight = torch.tensor((len(y_tr) - n_pos) / n_pos, device=device)
    print(f"pos_weight = {pos_weight.item():.1f} (fraud is rare, so each fraud example counts more)")

    model = GRUFraudModel(input_size=len(cols), hidden_size=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc, best_state, bad_epochs = -1.0, None, 0
    x_va, m_va, y_va, _ = data["val"]
    for epoch in range(1, epochs + 1):
        start = time.time()
        order = torch.randperm(len(y_tr))
        losses = []
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            losses.append(train_step(model, optimizer, loss_fn,
                                     x_tr[idx].to(device), m_tr[idx].to(device), y_tr[idx].to(device)))
        val_auc = average_precision_score(y_va.numpy(), predict(model, x_va, m_va, device))
        print(f"epoch {epoch:2d}   train loss {np.mean(losses):.4f}   val PR-AUC {val_auc:.4f}   ({time.time() - start:.0f} s)")

        # Early stopping: keep the best model on VAL, stop when it stops improving
        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"val PR-AUC did not improve for {patience} epochs, stopping")
                break

    model.load_state_dict(best_state)

    # Predictions in the format of evaluate.py
    os.makedirs("predictions", exist_ok=True)
    scores = {}
    for split in TEST_SPLITS:
        x, mask, y, ids = data[split]
        s = predict(model, x, mask, device)
        scores[split] = (y.numpy(), s)
        pd.DataFrame({"txn_id": ids.astype(str), "score": s}).to_csv(
            f"predictions/{name}_{version}_{split}.csv", index=False)

    # Quick summary (the official table comes from evaluate.py)
    thr = threshold_at_fpr(*scores["val"])
    summary = {}
    for split in ["test_seen", "test_unseen"]:
        y, s = scores[split]
        summary[split] = (average_precision_score(y, s), recall_at(y, s, thr))
        print(f"{split:12s} PR-AUC {summary[split][0]:.4f}   recall at FPR 1% {summary[split][1]:.3f}")

    # Everything the app needs to use the model
    os.makedirs("artifacts", exist_ok=True)
    torch.save({"state_dict": best_state, "feature_cols": cols, "seq_len": seq_len, "hidden": hidden,
                "mean": mean.to_dict(), "std": std.to_dict(), "threshold": thr},
               f"artifacts/{name}.pt")

    with open("experiments/log.csv", "a", newline="") as f:
        csv.writer(f).writerow([
            f"{name}-{date.today()}-{int(time.time()) % 100000}", date.today(), "Xusan", name, version, feature_set,
            f"seq_len={seq_len};hidden={hidden};lr={lr};batch={batch_size};seed={seed}"
            + (";shuffled_labels" if shuffle_labels else ""),
            f"{summary['test_seen'][0]:.4f}", f"{summary['test_unseen'][0]:.4f}",
            f"{summary['test_seen'][1]:.3f}", f"{summary['test_unseen'][1]:.3f}",
            f"best val PR-AUC {best_auc:.4f}"])
    print(f"Saved artifacts/{name}.pt, predictions/{name}_{version}_*.csv, a row in experiments/log.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--overfit", action="store_true", help="only the overfit check on fake data")
    p.add_argument("--version", default="v2")
    p.add_argument("--features", choices=["all", "raw"], default="all")
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--device", default="cpu", help="cpu or mps (Mac GPU)")
    p.add_argument("--seed", type=int, default=0, help="random start; seed != 0 saves as <name>_s<seed>")
    p.add_argument("--shuffle-labels", action="store_true", help="leakage check: train on shuffled labels")
    a = p.parse_args()

    if a.overfit:
        overfit_check()
    else:
        train_real(a.version, a.features, a.seq_len, a.hidden, a.epochs, a.batch_size, a.lr, a.patience, a.device,
                   seed=a.seed, shuffle_labels=a.shuffle_labels)


if __name__ == "__main__":
    main()
