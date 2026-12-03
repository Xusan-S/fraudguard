import torch
import torch.nn as nn

from models.gru import GRUManual


def test_matches_torch_gru():
    torch.manual_seed(0)
    I, H, B, T = 5, 8, 4, 7  # input size, hidden size, batch, sequence length
    mine = GRUManual(I, H)
    ref = nn.GRU(I, H, batch_first=True)

    # Give PyTorch's GRU exactly our weights
    with torch.no_grad():
        ref.weight_ih_l0.copy_(mine.cell.W_i.weight)
        ref.bias_ih_l0.copy_(mine.cell.W_i.bias)
        ref.weight_hh_l0.copy_(mine.cell.W_h.weight)
        ref.bias_hh_l0.copy_(mine.cell.W_h.bias)

    x = torch.randn(B, T, I)
    out_mine, h_mine = mine(x)
    out_ref, h_ref = ref(x)

    print("max difference:", (out_mine - out_ref).abs().max().item())
    assert torch.allclose(out_mine, out_ref, atol=1e-5)
    assert torch.allclose(h_mine, h_ref[0], atol=1e-5)


def test_padding_does_not_change_result():
    """A short history padded with zeros must give the same answer as the short history itself."""
    from models.gru import GRUFraudModel

    torch.manual_seed(0)
    model = GRUFraudModel(input_size=5, hidden_size=8)
    x_short = torch.randn(1, 4, 5)
    x_padded = torch.cat([x_short, torch.zeros(1, 3, 5)], dim=1)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.float32)
    assert torch.allclose(model(x_short), model(x_padded, mask), atol=1e-6)
