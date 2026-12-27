"""
Unidirectional gated recurrent unit classifier for time-resolved tactile inputs.
"""
import torch
from torch import nn

class GRU(nn.Module):
    """Two-layer unidirectional GRU with temporally averaged output logits."""

    def __init__(self, width, readout='mean_hidden'):
        """Initialize the recurrent layers and 21-class linear readout."""
        super().__init__()
        self.readout = readout
        self.gru = nn.GRU(9, width, num_layers=2, bidirectional=False)
        self.fc = nn.Linear(width, 21)

    def forward(self, x, lengths, instrument=False):
        """Return mean logits over valid timesteps and no spike-activity counts."""
        h, _ = self.gru(x)
        mask = (torch.arange(x.shape[0], device=x.device)[:, None] < lengths[None, :]).unsqueeze(-1)
        if self.readout == 'mean_hidden':
            return (self.fc((h * mask).sum(0) / lengths[:, None]), None)
        return ((self.fc(h) * mask).sum(0) / lengths[:, None], None)
