"""
Aggregate completed experiment results and calculate statistics across runs.
"""
from pathlib import Path
import json, csv
import pandas as pd
from .selection import resolve_jobs

def aggregate(jobs, root, output, partition='test'):
    """Export unique completed runs and grouped mean, sample standard deviation, and count summaries."""
    rows = []
    seen = set()
    for c, p, s in resolve_jobs(jobs, root):
        if p.name in seen:
            continue
        seen.add(p.name)
        path = p / f'{partition}.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing {partition} evaluation: {p}')
        m = json.loads(path.read_text())
        info = json.loads((p / 'config.json').read_text())
        split = info['split_metadata']
        row = dict(run_id=p.name, **c.to_dict(), stride_ms=c.stride_ms, split_kind=split['kind'], holdout_value=split['value'], best_epoch=s['best_epoch'], stopping_epoch=s['stopping_epoch'], training_seconds=s['training_seconds'])
        for k, v in m.items():
            if k == 'workload_means':
                row.update(v)
            elif k == 'throughput':
                row.update({'throughput_' + kk: vv for kk, vv in v.items()})
            else:
                row[k] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    group = ['model', 'input_duration', 'hidden_width', 'window_ms', 'overlap_percent', 'learning_rate', 'split_kind', 'holdout_value', 'spiking_backend', 'microbatch_strategy', 'microbatch_balance', 'activation_budget', 'eval_activation_budget', 'matmul_precision', 'gru_readout', 'gradient_clip_norm']
    numeric = [k for k in ('accuracy', 'type_accuracy', 'eligible_accuracy', 'coverage', 'eligibility', 'parameters', 'spike_density_percent', 'dense_classifier_macs', 'event_synaptic_accumulations', 'encoder_updates_effective', 'throughput_samples_per_second', 'best_epoch', 'training_seconds') if k in df]
    df.groupby(group, dropna=False)[numeric].agg(['mean', 'std', 'count']).to_csv(out.with_name(out.stem + '_mean_sd.csv'))
    print(f'Aggregated {len(df)} unique runs: {out}')
