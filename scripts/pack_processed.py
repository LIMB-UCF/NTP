"""Pack segmented trial CSV files into an indexed archive of analog signals."""
import argparse, re, sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from ntp.constants import TEXTURES, SPEEDS, PSEUDO_FORCES, SCHEMA
from ntp.data.storage import atomic_npz, sample_id
PATTERN = re.compile('Data\\[Texture\\((\\d{3})\\)\\]\\[Speed\\((\\d+)\\)\\]\\[Force\\(([0-9.]+)\\)\\]\\[Trial\\((\\d+)\\)\\]\\.csv$')

def pack(source, output, expected_trials=100):
    """Validate and pack the complete processed CSV condition grid into a float64 analog NPZ archive."""
    paths = {}
    for path in Path(source).rglob('*.csv'):
        m = PATTERN.fullmatch(path.name)
        if not m:
            raise ValueError(f'Unrecognized CSV: {path}')
        tex, speed, force, trial = m.groups()
        key = (tex, int(speed) / 60, float(force), int(trial))
        if key in paths:
            raise ValueError(f'Duplicate trial {key}')
        paths[key] = path
    expected = set(product(TEXTURES, SPEEDS, PSEUDO_FORCES, range(1, expected_trials + 1)))
    if set(paths) != expected:
        raise ValueError(f'Expected {len(expected)} unique trials, got {len(paths)}; missing {sorted(expected - set(paths))[:10]}, extra {sorted(set(paths) - expected)[:10]}')
    values = []
    offsets = [0]
    keys = sorted(paths)
    for i, key in enumerate(keys):
        a = pd.read_csv(paths[key], header=None).to_numpy(dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 11 or (not len(a)) or (not np.isfinite(a).all()) or (a[:, 10].max() <= 0):
            raise ValueError(f'Invalid data: {paths[key]}')
        values.append(a)
        offsets.append(offsets[-1] + len(a))
        if (i + 1) % 1000 == 0:
            print(f'Packed {i + 1}/{len(keys)}', flush=True)
    a = np.concatenate(values)
    del values
    texture, speed, force, trial = zip(*keys)
    atomic_npz(output, schema_version=SCHEMA, signals=a[:, :9], load_cell=a[:, 9], timestamps=a[:, 10], offsets=np.array(offsets, np.int64), texture_codes=np.array(texture), labels=np.array([TEXTURES.index(t) for t in texture], np.int64), speeds=np.array(speed, np.int16), pseudo_forces=np.array(force, np.float64), trial_numbers=np.array(trial, np.int16), sample_ids=np.array([sample_id(*k) for k in keys]))
    print(f'Wrote {output}: {len(keys)} trials, {len(a)} analog rows, {Path(output).stat().st_size / 1000000.0:.1f} MB')
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/processed')
    p.add_argument('--output', default='data/processed.npz')
    p.add_argument('--expected-trials', type=int, default=100)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if Path(a.output).exists() and (not a.overwrite):
        sys.exit('Output exists; use --overwrite deliberately.')
    pack(a.source, a.output, a.expected_trials)
