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

        # Reset gate: how much of the old memory to use when building the new candidate
        r = torch.sigmoid(i_r + h_r)
        # Update gate: how much of the old memory to keep (1 = keep old, 0 = take new)
        z = torch.sigmoid(i_z + h_z)
        # Candidate memory: the new operation plus the part of memory that r lets through
        n = torch.tanh(i_n + r * h_n)
        # New memory: mix of the candidate and the old memory, controlled by z
        h_new = (1 - z) * n + z * h
        return h_new


class GRUManual(nn.Module):
    """Runs the cell over a whole sequence of operations."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = GRUCellManual(input_size, hidden_size)

    def forward(self, x, mask=None):
        # x: (batch, seq_len, input_size)
        # mask: (batch, seq_len), 1 = real operation, 0 = padding (optional)
        batch, seq_len, _ = x.shape
        h = x.new_zeros(batch, self.cell.hidden_size)
        outputs = []
        for t in range(seq_len):
            h_new = self.cell(x[:, t, :], h)
            if mask is None:
                h = h_new
            else:
                m = mask[:, t].unsqueeze(1).to(h.dtype)  # (batch, 1)
                h = m * h_new + (1 - m) * h  # on a padding step keep the old memory
            outputs.append(h)
        return torch.stack(outputs, dim=1), h


class GRUFraudModel(nn.Module):
    """History of a user's operations -> how likely the LAST operation is fraud."""

    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.gru = GRUManual(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, 1)  # memory -> one number

    def forward(self, x, mask=None):
        _, h_last = self.gru(x, mask)
        # Returns logits (any real number). sigmoid(logit) = probability of fraud.
        return self.head(h_last).squeeze(1)
