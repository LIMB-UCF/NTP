"""Generate a shared perturbed archive and evaluate selected run(s). No retraining."""
import argparse, json
from pathlib import Path
import numpy as np
from ntp.data.storage import Packed, atomic_json
from ntp.data.splits import load
from ntp.encoding.perturbations import perturbation, training_scale
from ntp.encoding.encode import encode_dataset
from ntp.training.trainer import evaluate_run
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--processed', default='data/processed.npz')
    p.add_argument('--mode', choices=['pointwise', 'gain', 'offset'], required=True)
    p.add_argument('--magnitude', type=float, required=True)
    p.add_argument('--noise-seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--authorize-test', action='store_true')
    a = p.parse_args()
    if not a.authorize_test:
        p.error('Requires --authorize-test')
    analog = Packed(a.processed, 'processed')
    first = json.loads((Path(a.runs[0]) / 'config.json').read_text())['config']
    clean = Packed(first['data'])
    splits, meta = load(clean, first['split'])
    if not np.array_equal(analog.sample_ids, clean.sample_ids) or analog.digest != str(clean.source_sha256):
        raise ValueError('Analog source mismatch')
    for run in a.runs:
        c = json.loads((Path(run) / 'config.json').read_text())['config']
        other, _ = load(clean, c['split'])
        if any((not np.array_equal(other[k], splits[k]) for k in splits)):
            raise ValueError('Run group must share split, including training scale')
    scale = training_scale(analog, splits['train']) if a.mode == 'offset' else None
    tag = f"{a.mode}_magnitude-{a.magnitude}_noise-seed-{a.noise_seed}_{clean.digest[:12]}_split-{__import__('hashlib').sha256(splits['train'].tobytes()).hexdigest()[:12]}"
    path = Path('data/perturbed') / (tag + '.npz')
    metadata = dict(mode=a.mode, magnitude=a.magnitude, noise_seed=a.noise_seed, scale=scale.tolist() if scale is not None else None, split=meta, scope='test indices only; other trials retain clean spikes')
    if not path.exists():
        encode_dataset(a.processed, path, perturbation(a.mode, a.magnitude, a.noise_seed, scale), metadata, base_spikes=first['data'], perturb_indices=splits['test'])
    for run in a.runs:
        out = Path(run) / 'perturbations' / tag
        result = evaluate_run(run, a.device, 'test', str(path), out)
        print(run, result['accuracy'])
        base = Path(run) / 'test.npz'
        if base.exists():
            with np.load(base, allow_pickle=False) as b, np.load(out / 'test.npz', allow_pickle=False) as q:
                common, bi, qi = np.intersect1d(b['sample_ids'][b['first_spike_eligible']], q['sample_ids'][q['first_spike_eligible']], return_indices=True)
                bc = b['predictions'][b['first_spike_eligible']] == b['labels'][b['first_spike_eligible']]
                qc = q['predictions'][q['first_spike_eligible']] == q['labels'][q['first_spike_eligible']]
                atomic_json(out / 'matched_eligibility.json', dict(n=len(common), clean_accuracy=float(100 * bc[bi].mean()) if len(common) else None, perturbed_accuracy=float(100 * qc[qi].mean()) if len(common) else None))
