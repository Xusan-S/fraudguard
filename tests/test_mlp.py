"""Our NumPy MLP: backprop is right, it can learn, and the app scores exactly like training."""
import inspect

import numpy as np

from features.build import FEATURE_COLUMNS, INPUT_COLUMNS, build_features
from models import mlp_numpy
from models.mlp_numpy import MLP, Adam, fit_scaler, gradient_check, load, loss_and_grads, save, scale
from simulator.generate import generate, load_config


def test_backprop_matches_numerical_gradient():
    assert gradient_check() < 1e-6
    assert gradient_check(layers=(4, 8, 1), pos_weight=1.0, l2=0.0, seed=3) < 1e-6


def test_learns_ten_examples_by_heart():
    """If a network cannot memorise 10 examples, there is a bug (same check as the GRU)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 6)).astype(np.float32)
    y = np.array([0, 1] * 5, dtype=np.float32)
    model = MLP([6, 16, 1], seed=0)
    opt = Adam(model.params(), lr=0.01)
    first, _ = loss_and_grads(model, X, y, pos_weight=1.0)
    for _ in range(500):
        loss, grads = loss_and_grads(model, X, y, pos_weight=1.0)
        opt.step(model.params(), grads)
    assert loss < 0.01 < first
    assert ((model.predict_proba(X) > 0.5) == (y == 1)).all()


def test_written_from_scratch():
    source = inspect.getsource(mlp_numpy)
    for ready_made in ["MLPClassifier", "torch", "keras", "tensorflow"]:
        assert ready_made not in source.replace("no PyTorch", "")


def test_app_score_equals_training_score(tmp_path):
    """The saved model scores an operation in the app exactly as on the training features."""
    cfg = load_config("configs/simulator.yaml")
    cfg["n_users"] = 40
    txns, _, _ = generate(cfg)
    feats = build_features(txns)
    X = feats[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    mean, std = fit_scaler(X)
    model = MLP([len(FEATURE_COLUMNS), 8, 1], seed=1)
    path = tmp_path / "mlp.npz"
    save(path, model, FEATURE_COLUMNS, mean, std, 0.5)
    offline = model.predict_proba(scale(X, mean, std))

    scorer = load(str(path))
    assert scorer.threshold == 0.5
    df = txns.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    for user_id in df["user_id"].unique()[:3]:
        user = df[df["user_id"] == user_id]
        k = len(user) - 1  # the last operation, with all the history before it
        txn_id = user["txn_id"].iloc[k]
        app_score = scorer.score(user.iloc[:k][INPUT_COLUMNS], user.iloc[k][INPUT_COLUMNS].to_dict())
        row = np.flatnonzero(feats["txn_id"].to_numpy() == txn_id)[0]
        assert abs(app_score - offline[row]) < 1e-5
