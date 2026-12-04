"""The app must get exactly the same score as the training pipeline for the same operation."""
import torch

from features.build import FEATURE_COLUMNS, build_features
from models.gru import GRUFraudModel
from models.gru_scorer import GRUScorer
from models.sequences import build_sequences
from simulator.generate import generate, load_config


def test_app_score_equals_training_pipeline(tmp_path):
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 15
    txns, _, _ = generate(cfg)
    df = txns.merge(build_features(txns), on="txn_id")
    cols = list(FEATURE_COLUMNS)
    mean, std = df[cols].mean(), df[cols].std().replace(0, 1)

    # A small untrained model is enough: we compare two ways of computing the same thing
    torch.manual_seed(0)
    model = GRUFraudModel(len(cols), 16)
    path = tmp_path / "gru.pt"
    torch.save({"state_dict": model.state_dict(), "feature_cols": cols, "seq_len": 5, "hidden": 16,
                "mean": mean.to_dict(), "std": std.to_dict(), "threshold": 0.5}, path)

    # Way 1: training pipeline (features.parquet -> sequences -> model)
    x, mask, _, ids = build_sequences(df, cols, 5, mean, std)
    with torch.no_grad():
        offline = torch.sigmoid(model(x, mask)).numpy()
    offline_by_id = dict(zip(ids, offline))

    # Way 2: the app (raw history + one new operation -> score)
    scorer = GRUScorer(path)
    user_df = txns[txns["user_id"] == txns["user_id"].iloc[0]].sort_values("timestamp", kind="stable")
    for k in [0, 1, 3, 10, len(user_df) - 1]:
        txn = user_df.iloc[k].to_dict()
        online = scorer.score(user_df.iloc[:k], txn)
        assert abs(online - offline_by_id[txn["txn_id"]]) < 1e-5
