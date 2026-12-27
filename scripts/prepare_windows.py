"""
Precompute rate-window caches for specified durations and overlaps.
"""
import argparse
from ntp.data.storage import Packed
from ntp.data.windows import rate_cache
from ntp.constants import WINDOWS, OVERLAPS, DURATIONS
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/spikes.npz')
    p.add_argument('--windows', type=int, nargs='+', default=WINDOWS)
    p.add_argument('--overlaps', type=int, nargs='+', default=OVERLAPS)
    a = p.parse_args()
    d = Packed(a.data)
    for duration in DURATIONS:
        for w in a.windows:
            for o in a.overlaps:
                r, _ = rate_cache(d, w, w * (100 - o) // 100, duration)
                print(duration, w, o, len(r), flush=True)
