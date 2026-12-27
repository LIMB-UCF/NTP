"""Declarative sweeps. Generate offline lists; no shared mutable split or remote scheduler."""
from itertools import product
from ntp.constants import MODELS, DURATIONS, GRU_WIDTHS, SPEEDS, PSEUDO_FORCES, WINDOWS, OVERLAPS, CAPACITIES
from ntp.config import Config, SELECTION_FIELDS

def expand(spec, selected=None):
    """Expand an experiment specification into resolved configurations using optional selected hyperparameters."""
    kind = spec['experiment']
    base = spec.get('defaults', {})
    models = spec.get('models', list(MODELS))
    durations = spec.get('input_durations', list(DURATIONS))
    seeds = spec.get('seeds', [0])
    capacities = spec.get('capacities', [1000])
    out = []
    for model, duration, seed, capacity in product(models, durations, seeds, capacities):
        rate = model in ('snn', 'ann')
        tuned = (selected or {}).get(f'{model}:{duration}', {})
        c = dict(base, model=model, input_duration=duration, seed=seed, hidden_width=GRU_WIDTHS[capacity] if model == 'gru' else capacity)
        if model in ('snn', 'tsnn'):
            c.setdefault('spiking_backend', 'fused')
        c.update({k: v for k, v in tuned.items() if k in SELECTION_FIELDS})
        c.setdefault('window_ms', 100 if model == 'snn' and duration == 'full' else 50 if rate else None)
        c.setdefault('overlap_percent', 40 if model == 'ann' and duration == 'first_spike' else 60 if rate else None)
        if not rate:
            c.update(window_ms=None, overlap_percent=None)
        c['split'] = f'data/splits/standard_seed-{seed}.npz'
        if kind == 'window_ablation':
            if not rate:
                continue
            for w, o in product(spec.get('windows', WINDOWS), spec.get('overlaps', OVERLAPS)):
                out.append(Config.from_dict(dict(c, window_ms=w, overlap_percent=o)).to_dict())
        elif kind == 'learning_rate':
            for lr in spec.get('learning_rates', [0.0001, 0.0002, 0.001]):
                out.append(Config.from_dict(dict(c, learning_rate=lr)).to_dict())
        elif kind in ('holdout', 'combination_holdout'):
            values = [('speed', SPEEDS), ('pseudo_force', PSEUDO_FORCES)] if kind == 'holdout' else [('combination', range(5))]
            for axis, levels in values:
                for v in levels:
                    out.append(Config.from_dict(dict(c, split=f'data/splits/holdout_{axis}-{v}_seed-{seed}.npz')).to_dict())
        elif kind in ('standard', 'repeated_seeds', 'width_ablation'):
            out.append(Config.from_dict(c).to_dict())
        else:
            raise ValueError(f'Unknown experiment {kind}')
    if not out:
        raise ValueError('Empty experiment')
    return out
