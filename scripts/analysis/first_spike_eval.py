"""Test full-length-trained checkpoints on eligible FS prefixes (without retraining)."""
import argparse, json
from dataclasses import replace
from pathlib import Path
from ntp.config import Config
from ntp.data.storage import Packed
from ntp.data.splits import load
from ntp.data.dataset import Dataset
from ntp.models.factory import make_model
from ntp.training.trainer import setup
from ntp.training.checkpoints import load_torch
from ntp.evaluation.evaluator import evaluate
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--authorize-test', action='store_true')
    a = p.parse_args()
    if not a.authorize_test:
        p.error('Requires --authorize-test')
    for r in map(Path, a.runs):
        c = Config.from_dict(json.loads((r / 'config.json').read_text())['config'])
        d = Packed(c.data)
        s, _ = load(d, c.split)
        device = setup(c, a.device)
        m = make_model(c).to(device)
        m.load_state_dict(load_torch(r / 'best_model.pt', device))
        ds = Dataset(d, replace(c, input_duration='first_spike'))
        print(r, evaluate(m, ds, s['test'], device, r / 'first_spike_input', 'test'))
