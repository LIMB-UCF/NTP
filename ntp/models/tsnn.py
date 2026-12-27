"""
Temporal spiking classifier with persistent membrane states across timesteps.
"""
import torch
from .lif import LIFStack

class TemporalSNN(LIFStack):
    """Spiking network that processes time-resolved inputs sequentially."""

    def __init__(self, width, precompute=True, backend='reference'):
        """Initialize the LIF stack and configure input-current precomputation."""
        super().__init__(width, backend)
        self.precompute = precompute

    def forward(self, x, lengths, instrument=False):
        """Process time-major spike sequences and accumulate output and optional layer counts over valid timesteps."""
        if self.backend != 'reference':
            a, b, c = self.layer_sequences(x, x.shape[0])
            mask = torch.arange(x.shape[0], device=x.device)[:, None] < lengths[None, :]
            counts = torch.stack([(v.detach().sum(2) * mask).sum(0) for v in (a, b, c)], 1) if instrument else None
            return ((c * mask.unsqueeze(-1)).sum(0), counts)
        mem = self.reset()
        out = x.new_zeros((x.shape[1], 21))
        counts = x.new_zeros((x.shape[1], 3)) if instrument else None
        currents = self.fc1(x).unbind(0) if self.precompute else (self.fc1(value) for value in x.unbind(0))
        for t, current in enumerate(currents):
            s, mem = self.step(current, mem)
            mask = (t < lengths).unsqueeze(1)
            out = out + s[2] * mask
            if instrument:
                counts += torch.stack([v.detach().sum(1) for v in s], 1) * mask
        return (out, counts)
