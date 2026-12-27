"""
Rate-window generation and caching for packed spike trains.
"""
import numpy as np
from pathlib import Path
from ntp.data.storage import atomic_npz

def rate_windows(spikes, window, stride):
    """Compute per-channel spike rates with cumulative counts and the legacy partial-window rule."""
    if not 0 < stride <= window or not len(spikes):
        raise ValueError('Invalid window/stride/sequence')
    t = len(spikes)
    count = 1 + max(0, (t - window + stride - 1) // stride)
    starts = np.arange(count) * stride
    ends = np.minimum(starts + window, t)
    prefix = np.concatenate([np.zeros((1, 9), np.int32), np.cumsum(spikes, axis=0, dtype=np.int32)])
    return (prefix[ends] - prefix[starts]).astype(np.float32) / (ends - starts).astype(np.float32)[:, None]

def rate_cache(data, window, stride, duration, root='data/cache/rates'):
    """Load or generate packed rate vectors and trial offsets for a dataset and window configuration."""
    path = Path(root) / f'{data.digest[:16]}_{duration}_window-{window}ms_stride-{stride}ms_v2.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['dataset_sha256']) != data.digest:
                raise ValueError('Cache fingerprint mismatch')
            return (z['rates'], z['offsets'])
    rates = []
    offsets = [0]
    for i in range(data.n):
        sl = data.trial(i)
        x = data.spikes[sl]
        if duration == 'first_spike':
            x = x[:int(data.first_spike_cutoffs[i])] if data.first_spike_eligible[i] else x[:0]
        r = rate_windows(x, window, stride) if len(x) else np.empty((0, 9), np.float32)
        rates.append(r)
        offsets.append(offsets[-1] + len(r))
    r = np.concatenate(rates)
    o = np.array(offsets, np.int64)
    atomic_npz(path, rates=r, offsets=o, dataset_sha256=data.digest)
    return (r, o)
