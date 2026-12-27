"""
Evaluate saved checkpoints at fixed evidence deadlines and save latency-accuracy curves.
"""
import argparse, json
from pathlib import Path
import numpy as np
from ntp.config import Config
from ntp.data.storage import Packed, atomic_npz
from ntp.data.splits import load
from ntp.data.dataset import Dataset
from ntp.models.factory import make_model
from ntp.training.trainer import setup
from ntp.training.checkpoints import load_torch
from ntp.evaluation.latency import latency_curve
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--step-ms', type=int, default=25)
    p.add_argument('--eligible-only', action='store_true')
    p.add_argument('--authorize-test', action='store_true')
    a = p.parse_args()
    if not a.authorize_test:
        p.error('Requires --authorize-test')
    for r in map(Path, a.runs):
        c = Config.from_dict(json.loads((r / 'config.json').read_text())['config'])
        d = Packed(c.data)
        s, _ = load(d, c.split)
        ids = s['test']
        ids = ids[d.first_spike_eligible[ids]] if a.eligible_only else ids
        ds = Dataset(d, c)
        device = setup(c, a.device)
        m = make_model(c).to(device)
        m.load_state_dict(load_torch(r / 'best_model.pt', device))
        deadlines = list(range(a.step_ms, int(d.lengths[ids].max()) + a.step_ms, a.step_ms))
        curve = latency_curve(m, ds, ids, deadlines, device)
        atomic_npz(r / ('latency_eligible.npz' if a.eligible_only else 'latency_all.npz'), **curve)
