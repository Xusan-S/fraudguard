"""Turns a table of transactions into sequences for the GRU.

For every transaction we take the same user's last `seq_len` operations up to and
including it (never the future, never another user), keep them in time order,
pad with zeros on the right and build a mask. The label is is_fraud of that last operation.
"""
import numpy as np
import pandas as pd
import torch


def add_time_delta(df):
    """New column: log(1 + minutes since the user's previous operation), 0 for the first one."""
    df = df.sort_values(["user_id", "timestamp"]).copy()
    minutes = df.groupby("user_id")["timestamp"].diff().dt.total_seconds() / 60
    df["log_minutes_since_prev"] = np.log1p(minutes.fillna(0).clip(lower=0))
    return df


def fit_scaler(train_df, feature_cols):
    """Mean and std of every feature. Fit on TRAIN users only, then reuse for val/test."""
    mean = train_df[feature_cols].mean()
    std = train_df[feature_cols].std().replace(0, 1)  # avoid division by zero
    return mean, std


def build_sequences(df, feature_cols, seq_len=20, mean=None, std=None):
    """
    df: one row per transaction with txn_id, user_id, timestamp, is_fraud and feature_cols.
    Returns x (n, seq_len, n_features), mask (n, seq_len), y (n,), txn_ids (n,).
    """
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    feats = df[feature_cols].astype("float32")
    if mean is not None:
        feats = (feats - mean[feature_cols]) / std[feature_cols]
    values = feats.to_numpy(dtype=np.float32)

    n, n_features = values.shape
    x = np.zeros((n, seq_len, n_features), dtype=np.float32)
    mask = np.zeros((n, seq_len), dtype=np.float32)

    # After sorting, each user's rows are consecutive. pos = index of the row inside its user.
    pos = df.groupby("user_id", sort=False).cumcount().to_numpy()
    for i in range(n):
        k = min(pos[i] + 1, seq_len)           # how many real operations fit in the window
        x[i, :k] = values[i - k + 1 : i + 1]   # oldest ... current, in time order
        mask[i, :k] = 1.0

    y = df["is_fraud"].to_numpy(dtype=np.float32)
    return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(y), df["txn_id"].to_numpy()
