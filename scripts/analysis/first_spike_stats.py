"""
Summarize original and truncated durations and per-trial first-spike reductions.
"""
import argparse, json, numpy as np
from ntp.data.storage import Packed, atomic_json

def describe(x):
    """Return count, mean, median, and sample standard deviation for an array."""
    return dict(n=len(x), mean=float(np.mean(x)), median=float(np.median(x)), sample_sd=float(np.std(x, ddof=1)) if len(x) > 1 else None)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/spikes.npz')
    p.add_argument('--output', default='results/summaries/first_spike.json')
    a = p.parse_args()
    d = Packed(a.data)
    e = d.first_spike_eligible
    before = d.lengths[e]
    after = d.first_spike_cutoffs[e]
    if not e.any():
        raise ValueError('No eligible trials')
    r = dict(all_original_ms=describe(d.lengths), eligible_original_ms=describe(before), eligible_truncated_ms=describe(after), per_trial_reduction_percent=describe(100 * (1 - after / before)), skipped_percent=float(100 * (1 - e.mean())), ratio_of_medians_reduction_percent=float(100 * (1 - np.median(after) / np.median(before))))
    atomic_json(a.output, r)
    print(json.dumps(r, indent=2))
