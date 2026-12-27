"""Compute cutoff distributions for the holdout tests and Figure 2 conditions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(metadata, tables):
    """Pool trials by test condition and take quartiles over eligible cutoffs."""
    with np.load(metadata, allow_pickle=False) as data:
        speed = data['speeds']
        displacement = data['pseudo_forces']
        texture = data['texture_codes']
        cutoff = data['first_spike_cutoffs']
        eligible = data['first_spike_eligible'].astype(bool)
    speeds, i = np.unique(speed, return_inverse=True)
    levels, j = np.unique(displacement, return_inverse=True)
    fold = (i + j) % 5
    groups = []
    for key, values, vector in [('speed', speeds, speed),
                                ('pseudo_force', levels, displacement),
                                ('combination', range(5), fold)]:
        for value in values:
            groups.append((key, value, vector == value))
    for v, f in [(20, 0.0), (20, 1.5), (40, 1.5)]:
        groups.append((f'texture_032_speed_{v}', f,
                       (texture == '032') & (speed == v) & (displacement == f)))
    rows = []
    for kind, value, mask in groups:
        times = cutoff[mask & eligible]
        rows.append([kind, value, int(mask.sum()), len(times),
                     100 * len(times) / mask.sum(), *np.percentile(times, [25, 50, 75])])
    results = pd.DataFrame(rows, columns=['group', 'value', 'trials', 'eligible',
                                         'coverage_pct', 'q25_ms', 'median_ms', 'q75_ms'])
    results.to_csv(tables / 'holdout_coverage_duration.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('--tables', type=Path, default=Path('results/tables'))
    args = parser.parse_args()
    summarize(args.metadata, args.tables)
