"""
Calculate trial-level and displacement-level load-cell statistics using an optional calibration scale.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from ntp.data.storage import Packed
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed.npz')
    p.add_argument('--output', default='results/summaries/load_cell.csv')
    p.add_argument('--scale', type=float, default=1.0, help='Only supply verified calibration scale')
    p.add_argument('--unit', default='original baseline-corrected units')
    a = p.parse_args()
    d = Packed(a.data, 'processed')
    means = np.array([d.load_cell[d.trial(i)].mean() * a.scale for i in range(d.n)])
    med = np.array([np.median(d.load_cell[d.trial(i)]) * a.scale for i in range(d.n)])
    df = pd.DataFrame(dict(sample_id=d.sample_ids, pseudo_force=d.pseudo_forces, trial_mean=means, trial_median=med))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_name(out.stem + '_trials.csv'), index=False)
    r = df.groupby('pseudo_force')[['trial_mean', 'trial_median']].agg(['mean', 'std', 'median', 'count'])
    r.to_csv(out)
    print(a.unit)
    print(r)
