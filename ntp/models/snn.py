"""
Rate-coded spiking classifier with independent simulation of input windows.
"""
import torch
from .lif import LIFStack

class RateSNN(LIFStack):
    """Spiking network that simulates each rate window with independent membrane states."""

    def __init__(self, width, steps, precompute=True, backend='reference'):
        """Initialize the LIF stack and configure simulation steps and input-current precomputation."""
        super().__init__(width, backend)
        self.num_steps = steps
        self.precompute = precompute

    def forward(self, x, lengths=None, instrument=False):
        """Simulate rate vectors and return accumulated output spikes and optional layer-wise spike counts."""
        if self.backend != 'reference':
            a, b, c = self.layer_sequences(x, self.num_steps, True)
            counts = torch.stack([v.detach().sum((0, 2)) for v in (a, b, c)], 1) if instrument else None
            return (c.sum(0), counts)
        mem = self.reset()
        out = x.new_zeros((len(x), 21))
        counts = x.new_zeros((len(x), 3)) if instrument else None
        cur = self.fc1(x) if self.precompute else None
        for _ in range(self.num_steps):
            s, mem = self.step(cur if cur is not None else self.fc1(x), mem)
            out = out + s[2]
            if instrument:
                counts += torch.stack([v.detach().sum(1) for v in s], 1)
        return (out, counts)
