"""
First-spike timing, eligibility, and truncation utilities.
"""

import numpy as np

def first_spike_info(spikes):
    """Return per-channel first-spike indices, the inclusive cutoff length, and eligibility."""
    present=spikes.any(axis=0)
    first=np.where(present,spikes.argmax(axis=0),-1).astype(np.int32)
    eligible=bool(present.all()); return first,int(first.max()+1) if eligible else -1,eligible
