"""Training loop for the GRU fraud model.

Run `python -m models.train_gru` for the overfit check on fake data:
if the model cannot learn 10 examples by heart, there is a bug in the code.
"""
import torch
import torch.nn as nn

from models.gru import GRUFraudModel


def train_step(model, optimizer, loss_fn, x, mask, y):
    """One step of training. Every neural network is trained with these 5 lines."""
    model.train()
    optimizer.zero_grad()      # 1. forget the gradients from the previous step
    logits = model(x, mask)    # 2. forward: what the model predicts now
    loss = loss_fn(logits, y)  # 3. loss: how wrong the predictions are
    loss.backward()            # 4. backward: gradient for every weight
    optimizer.step()           # 5. move every weight a little against its gradient
    return loss.item()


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
    return loss


if __name__ == "__main__":
    final_loss = overfit_check()
    if final_loss < 0.05:
        print("OK: the model can learn, the code works")
    else:
        print("WARNING: loss did not drop, look for a bug")
