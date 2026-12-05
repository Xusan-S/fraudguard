"""Our own MLP (multilayer perceptron) written with NumPy only: no PyTorch, no sklearn models.

What we wrote ourselves: forward pass, backpropagation, weighted binary cross-entropy,
the Adam optimizer, mini-batches, early stopping and a numerical gradient check.
Input: the features of ONE operation (features.build, the same 51 columns as the other models).
Output: probability that the operation is fraud.

    python -m models.mlp_numpy --gradcheck                       # backprop == numerical gradient?
    python -m models.mlp_numpy --version v2                      # default: hidden 64 32, lr 0.001
    python -m models.mlp_numpy --version v2 --hidden 32 --name mlp_h32      # experiment E5

Saves:
    artifacts/<name>.npz                         weights + scaler + threshold (everything the app needs)
    predictions/<name>_<version>_<split>.csv     txn_id, score for val, test_seen, test_unseen (contract 4)
    experiments/log.csv                          one new row

In the app (contract 5):
    scorer = load("artifacts/mlp.npz")
    p = scorer.score(history, txn)
    blocked = p > scorer.threshold
"""
import argparse
import csv
import json
import os
import time
from datetime import date

import numpy as np

CLIP = 10.0  # after scaling, a feature further than 10 std from the mean is cut to 10 (rare huge values)


# ------------------------------------------------------------------ the network

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def softplus(z):
    """log(1 + e^z) without overflow."""
    return np.logaddexp(0.0, z)


class MLP:
    """layers: [n_inputs, hidden_1, ..., hidden_k, 1]. ReLU in hidden layers, one logit at the end."""

    def __init__(self, layers, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.layers = list(layers)
        self.W, self.b = [], []
        for n_in, n_out in zip(layers[:-1], layers[1:]):
            # He initialisation: keeps the size of the signal the same from layer to layer with ReLU
            self.W.append((rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)).astype(dtype))
            self.b.append(np.zeros(n_out, dtype=dtype))

    def params(self):
        return self.W + self.b

    def forward(self, X):
        """Returns the logits (before the sigmoid) and what backward() needs to remember."""
        a = X
        cache = [X]                       # inputs of every layer
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if i < len(self.W) - 1:
                a = np.maximum(z, 0.0)    # ReLU
                cache.append(a)
            else:
                a = z                     # last layer: logit, the sigmoid is in the loss
        return a[:, 0], cache

    def backward(self, cache, dlogits):
        """Backpropagation: from dLoss/dlogit back to dLoss/dW and dLoss/db of every layer."""
        grad_W, grad_b = [None] * len(self.W), [None] * len(self.b)
        delta = dlogits[:, None]          # dLoss/dz of the last layer
        for i in reversed(range(len(self.W))):
            a_in = cache[i]
            grad_W[i] = a_in.T @ delta    # z = a_in @ W + b  ->  dz/dW = a_in
            grad_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (cache[i] > 0)  # through W, then through ReLU
        return grad_W + grad_b

    def predict_proba(self, X, batch_size=8192):
        out = [sigmoid(self.forward(X[i:i + batch_size])[0]) for i in range(0, len(X), batch_size)]
        return np.concatenate(out) if out else np.zeros(0)


def weighted_bce(logits, y, pos_weight):
    """Binary cross-entropy where a fraud example counts pos_weight times (fraud is ~1% of the data).
    Returns the mean loss and its gradient with respect to every logit."""
    n = len(y)
    loss = (pos_weight * y * softplus(-logits) + (1 - y) * softplus(logits)).mean()
    p = sigmoid(logits)
    dlogits = (pos_weight * y * (p - 1) + (1 - y) * p) / n
    return float(loss), dlogits


def loss_and_grads(model, X, y, pos_weight, l2=0.0):
    logits, cache = model.forward(X)
    loss, dlogits = weighted_bce(logits, y, pos_weight)
    grads = model.backward(cache, dlogits)
    if l2:  # weight decay on W only
        loss += 0.5 * l2 * sum(float((W ** 2).sum()) for W in model.W)
        grads = [g + l2 * W for g, W in zip(grads[:len(model.W)], model.W)] + grads[len(model.W):]
    return loss, grads


class Adam:
    """Adam: gradient descent with momentum (m) and a separate step size per weight (v)."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            m_hat = m / (1 - self.beta1 ** self.t)  # early steps: m and v start at 0, correct for it
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # in place: the model's arrays change


# ------------------------------------------------------------------ gradient check

def gradient_check(layers=(6, 5, 4, 1), n=20, pos_weight=3.0, l2=0.01, eps=1e-6, seed=0):
    """Backprop must agree with the numerical gradient (L(w + eps) - L(w - eps)) / (2 eps)
    for EVERY weight. Done in float64, otherwise rounding hides real bugs.
    Returns the largest relative error; below 1e-6 means backprop is right."""
    rng = np.random.default_rng(seed)
    model = MLP(layers, seed=seed, dtype=np.float64)
    for b in model.b:
        b += rng.standard_normal(b.shape) * 0.1  # non-zero biases, so their gradients are tested too
    X = rng.standard_normal((n, layers[0]))
    y = (rng.random(n) < 0.4).astype(float)

    _, grads = loss_and_grads(model, X, y, pos_weight, l2)
    worst = 0.0
    for p, g in zip(model.params(), grads):
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps
            plus, _ = loss_and_grads(model, X, y, pos_weight, l2)
            p[idx] = old - eps
            minus, _ = loss_and_grads(model, X, y, pos_weight, l2)
            p[idx] = old
            numeric = (plus - minus) / (2 * eps)
            rel = abs(numeric - g[idx]) / max(1e-8, abs(numeric) + abs(g[idx]))
            worst = max(worst, rel)
    return worst


# ------------------------------------------------------------------ scaling and saving

def fit_scaler(X):
    """Mean and std of every feature on TRAIN users only; the same numbers are used everywhere."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def scale(X, mean, std):
    return np.clip((X - mean) / std, -CLIP, CLIP).astype(np.float32)


def save(path, model, feature_cols, mean, std, threshold):
    arrays = {f"W{i}": W for i, W in enumerate(model.W)} | {f"b{i}": b for i, b in enumerate(model.b)}
    np.savez(path, layers=np.array(model.layers), feature_cols=np.array(feature_cols),
             mean=mean, std=std, threshold=np.array(threshold), **arrays)


class MLPScorer:
    """The saved MLP as the app uses it. Features are computed by the same code as in training."""

    def __init__(self, path):
        f = np.load(path, allow_pickle=False)
        self.model = MLP([int(n) for n in f["layers"]])
        self.model.W = [f[f"W{i}"] for i in range(len(self.model.W))]
        self.model.b = [f[f"b{i}"] for i in range(len(self.model.b))]
        self.feature_cols = [str(c) for c in f["feature_cols"]]
        self.mean, self.std = f["mean"], f["std"]
        self.threshold = float(f["threshold"])

    def score_features(self, feats):
        """feats: DataFrame or list of dicts with the feature columns."""
        import pandas as pd
        X = pd.DataFrame(feats)[self.feature_cols].to_numpy(dtype=np.float64)
        return self.model.predict_proba(scale(X, self.mean, self.std))

    def score(self, history, txn):
        from features.build import compute_features
        return float(self.score_features([compute_features(history, txn)])[0])


def load(path="artifacts/mlp.npz"):
    """Contract 5: load(path) -> object with .score(history, txn) and .threshold."""
    return MLPScorer(path)


# ------------------------------------------------------------------ training

def train(model, X, y, X_val, y_val, epochs=30, batch_size=512, lr=1e-3, pos_weight=None, l2=1e-5,
          patience=4, seed=0, verbose=True):
    """Mini-batch training with Adam. Keeps the weights of the epoch with the best val PR-AUC."""
    from sklearn.metrics import average_precision_score  # the metric only, not a model

    rng = np.random.default_rng(seed)
    if pos_weight is None:
        pos_weight = (y == 0).sum() / max(1, (y == 1).sum())  # "balanced": fraud weighs as much as honest
    opt = Adam(model.params(), lr=lr)
    best = (-1.0, None, 0)
    for epoch in range(1, epochs + 1):
        start = time.time()
        order = rng.permutation(len(y))
        losses = []
        for i in range(0, len(y), batch_size):
            idx = order[i:i + batch_size]
            loss, grads = loss_and_grads(model, X[idx], y[idx], pos_weight, l2)
            opt.step(model.params(), grads)
            losses.append(loss)
        val_auc = average_precision_score(y_val, model.predict_proba(X_val))
        if verbose:
            print(f"epoch {epoch:2d}   train loss {np.mean(losses):.4f}   val PR-AUC {val_auc:.4f}   "
                  f"({time.time() - start:.1f} s)")
        if val_auc > best[0]:
            best = (val_auc, [p.copy() for p in model.params()], epoch)
        elif epoch - best[2] >= patience:
            if verbose:
                print(f"val PR-AUC did not improve for {patience} epochs, stopping")
            break
    for p, saved in zip(model.params(), best[1]):
        p[...] = saved
    return best[0], best[2]


def threshold_at_fpr(y, score, max_fpr=0.01):
    """Same rule as evaluation/evaluate.py: at most 1% of honest operations score above it."""
    honest = np.sort(score[y == 0])[::-1]
    return float(honest[min(int(max_fpr * len(honest)), len(honest) - 1)])


def load_data(version, data_dir="data"):
    import pandas as pd
    from features.build import FEATURE_COLUMNS
    from simulator.generate import LABEL_COLUMNS

    folder = os.path.join(data_dir, version)
    txns = pd.read_parquet(os.path.join(folder, "transactions.parquet"),
                           columns=["txn_id", "user_id", "txn_type", "is_fraud"])
    feats = pd.read_parquet(os.path.join(folder, "features.parquet"))
    with open(os.path.join(folder, "splits.json")) as f:
        splits = json.load(f)
    df = txns.merge(feats, on="txn_id", how="left", validate="one_to_one")
    df["split"] = df["user_id"].astype(str).map(splits)
    df = df[df["txn_type"] != "income"]  # income stays in the history but is not scored (team decision)
    assert not set(LABEL_COLUMNS) & set(FEATURE_COLUMNS), "a label column is in the features!"
    return df, list(FEATURE_COLUMNS)


def main():
    p = argparse.ArgumentParser(description="Our NumPy MLP: training, predictions, saved model")
    p.add_argument("--gradcheck", action="store_true", help="only check backprop against numerical gradients")
    p.add_argument("--version", default="v2")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 32], help="sizes of hidden layers")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--pos-weight", type=float, help="weight of a fraud example (default: honest/fraud)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="mlp", help="artifacts/<name>.npz; the app loads artifacts/mlp.npz")
    a = p.parse_args()

    if a.gradcheck:
        err = gradient_check()
        print(f"largest relative error backprop vs numerical gradient: {err:.2e} -> "
              + ("OK" if err < 1e-6 else "BUG in backprop"))
        return

    import pandas as pd
    from sklearn.metrics import average_precision_score

    df, cols = load_data(a.version)
    train_df = df[df["split"] == "train"]
    mean, std = fit_scaler(train_df[cols].to_numpy(dtype=np.float64))
    data = {}
    for split in ["train", "val", "test_seen", "test_unseen"]:
        part = df[df["split"] == split]
        data[split] = (scale(part[cols].to_numpy(dtype=np.float64), mean, std),
                       part["is_fraud"].to_numpy(dtype=np.float32), part["txn_id"].to_numpy())
        print(f"{split:12s} {len(part):>8,} operations, fraud share {data[split][1].mean():.3%}")

    model = MLP([len(cols), *a.hidden, 1], seed=a.seed)
    X, y, _ = data["train"]
    best_auc, best_epoch = train(model, X, y, data["val"][0], data["val"][1], epochs=a.epochs,
                                 batch_size=a.batch, lr=a.lr, pos_weight=a.pos_weight, l2=a.l2, seed=a.seed)

    os.makedirs("predictions", exist_ok=True)
    scores = {}
    for split in ["val", "test_seen", "test_unseen"]:
        Xs, ys, ids = data[split]
        s = model.predict_proba(Xs)
        scores[split] = (ys, s)
        pd.DataFrame({"txn_id": ids, "score": s}).to_csv(f"predictions/{a.name}_{a.version}_{split}.csv", index=False)

    thr = threshold_at_fpr(*scores["val"])
    summary = {}
    for split in ["test_seen", "test_unseen"]:
        ys, s = scores[split]
        summary[split] = (average_precision_score(ys, s), float((s[ys == 1] > thr).mean()))
        print(f"{split:12s} PR-AUC {summary[split][0]:.4f}   recall at FPR 1% {summary[split][1]:.3f}")

    os.makedirs("artifacts", exist_ok=True)
    save(f"artifacts/{a.name}.npz", model, cols, mean, std, thr)

    with open("experiments/log.csv", "a", newline="") as f:
        csv.writer(f).writerow([
            f"{a.name}-{date.today()}-{int(time.time()) % 100000}", date.today(), "Amir", a.name, a.version, "all",
            f"hidden={'-'.join(map(str, a.hidden))};lr={a.lr};batch={a.batch};l2={a.l2};seed={a.seed}",
            f"{summary['test_seen'][0]:.4f}", f"{summary['test_unseen'][0]:.4f}",
            f"{summary['test_seen'][1]:.3f}", f"{summary['test_unseen'][1]:.3f}",
            f"best val PR-AUC {best_auc:.4f} at epoch {best_epoch}"])
    print(f"threshold {thr:.4f}. Saved artifacts/{a.name}.npz, predictions/{a.name}_{a.version}_*.csv, "
          "a row in experiments/log.csv")


if __name__ == "__main__":
    main()
