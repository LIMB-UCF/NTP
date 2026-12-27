"""
Encode a packed processed dataset into a packed spike-train archive.
"""
import argparse
from pathlib import Path
from ntp.encoding.encode import encode_dataset
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='data/processed.npz')
    p.add_argument('--output', default='data/spikes.npz')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if Path(a.output).exists() and (not a.overwrite):
        p.error('Output exists; use --overwrite deliberately')
    encode_dataset(a.source, a.output)
