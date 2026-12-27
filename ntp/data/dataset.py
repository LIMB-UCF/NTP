"""
Dataset interface for full-length and first-spike classifier inputs.
"""
import numpy as np
from .windows import rate_cache

class Dataset:
    """Access packed trial inputs using a resolved classifier configuration."""

    def __init__(self, packed, cfg):
        """Set effective trial lengths and load rate-window caches when required."""
        self.data = packed
        self.cfg = cfg
        self.lengths = packed.lengths if cfg.input_duration == 'full' else packed.first_spike_cutoffs
        if cfg.rate:
            self.rates, self.rate_offsets = rate_cache(packed, cfg.window_ms, cfg.stride_ms, cfg.input_duration)

    def eligible(self, ids):
        """Return all requested indices or only first-spike-eligible indices."""
        return np.asarray(ids, dtype=np.int64) if self.cfg.input_duration == 'full' else np.asarray(ids, dtype=np.int64)[self.data.first_spike_eligible[ids]]

    def spikes(self, i):
        """Return a trial spike sequence restricted to its effective input length."""
        a = self.data.offsets[i]
        return self.data.spikes[a:a + self.lengths[i]]

    def input(self, i):
        """Return the cached rate vectors or time-resolved spikes for one trial."""
        if self.cfg.rate:
            a, b = self.rate_offsets[i:i + 2]
            return self.rates[a:b]
        return self.spikes(i)

    def count(self, i):
        """Return the number of rate windows or effective timesteps for one trial."""
        return int(self.rate_offsets[i + 1] - self.rate_offsets[i]) if self.cfg.rate else int(self.lengths[i])
