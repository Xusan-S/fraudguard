import torch
import torch.nn as nn


class GRUCellManual(nn.Module):
    """One GRU step, written by hand (same formulas as PyTorch's nn.GRU)."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # All three gates at once, in PyTorch's order: r | z | n
        self.W_i = nn.Linear(input_size, 3 * hidden_size)   # acts on the operation x_t
        self.W_h = nn.Linear(hidden_size, 3 * hidden_size)  # acts on the memory h_{t-1}

    def forward(self, x, h):
        # x: (batch, input_size), h: (batch, hidden_size)
        i_r, i_z, i_n = self.W_i(x).chunk(3, dim=1)
        h_r, h_z, h_n = self.W_h(h).chunk(3, dim=1)

        r = ...      # TODO: reset gate
        z = ...      # TODO: update gate
        n = ...      # TODO: candidate memory (r is applied to h_n!)
        h_new = ...  # TODO: mix old memory h and candidate n using z
        return h_new


class GRUManual(nn.Module):
    """Runs the cell over a whole sequence of operations."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = GRUCellManual(input_size, hidden_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.cell.hidden_size)
        outputs = []
        for t in range(seq_len):
            h = self.cell(x[:, t, :], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1), h
