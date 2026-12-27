"""
Evaluate classifiers and save trial-level predictions and computational statistics.
"""
import numpy as np, torch
import importlib.metadata
from ntp.constants import TYPE_MAP
from ntp.data.batching import logical_batches, microbatches, forward_trials, restore_order
from ntp.data.storage import atomic_npz, atomic_json
from ntp.training.objectives import weighted_loss
from .workload import per_trial
from .timing import throughput

@torch.no_grad()
def evaluate(model, ds, ids, device, output_dir, partition, measure_throughput=True):
    """Evaluate eligible trials and save predictions, activity, workload, accuracy, and optional throughput."""
    model.eval()
    ids = np.asarray(ids, np.int64)
    eligible = ds.eligible(ids)
    outputs = []
    activity = []
    pads = []
    executed = []
    loss = 0.0
    weights = 0.0
    if not len(eligible):
        raise ValueError(f'No eligible samples in {partition}')
    for batch in logical_batches(eligible, ds.cfg.batch_size):
        for micro in microbatches(ds, batch, ds.cfg.eval_activation_budget):
            out, act, lengths, y, pad = forward_trials(model, ds, micro, device, True)
            a, b = weighted_loss(out, y, lengths)
            loss += a.item()
            weights += b.item()
            outputs.append(out.cpu().numpy())
            if act is not None:
                activity.append(act.cpu().numpy())
            pads.extend([pad or 0] * len(micro))
            executed.extend(micro)
    order = restore_order(eligible, executed)
    scores = np.concatenate(outputs)[order]
    y = ds.data.labels[eligible]
    pred = scores.argmax(1)
    tm = np.asarray(TYPE_MAP)
    fs = ds.data.first_spike_eligible[eligible]
    corr = pred == y
    typ = tm[pred] == tm[y]
    w = per_trial(ds, eligible, np.concatenate(activity)[order] if activity else None, np.asarray(pads)[order])
    payload = dict(indices=eligible, sample_ids=ds.data.sample_ids[eligible], requested_indices=ids, requested_sample_ids=ds.data.sample_ids[ids], requested_first_spike_eligible=ds.data.first_spike_eligible[ids], labels=y, predictions=pred, scores=scores, texture_codes=ds.data.texture_codes[eligible], speeds=ds.data.speeds[eligible], pseudo_forces=ds.data.pseudo_forces[eligible], trial_numbers=ds.data.trial_numbers[eligible], **w)
    summary = dict(evaluation_device=str(device), evaluation_gpu=torch.cuda.get_device_name(device) if torch.device(device).type == 'cuda' else None, evaluation_torch_version=str(torch.__version__), evaluation_spiking_backend=ds.cfg.spiking_backend, evaluation_microbatch_strategy=ds.cfg.microbatch_strategy, evaluation_matmul_precision=ds.cfg.matmul_precision, requested=len(ids), evaluated=len(eligible), eligible_count=int(ds.data.first_spike_eligible[ids].sum()), coverage=len(eligible) / len(ids), eligibility=float(ds.data.first_spike_eligible[ids].mean()), loss=loss / weights, accuracy=float(corr.mean() * 100), type_accuracy=float(typ.mean() * 100), eligible_accuracy=float(corr[fs].mean() * 100) if fs.any() else None, eligible_type_accuracy=float(typ[fs].mean() * 100) if fs.any() else None, parameters=sum((p.numel() for p in model.parameters() if p.requires_grad)), workload_means={k: float(np.mean(v)) for k, v in w.items() if k != 'first_spike_eligible'})
    if 'spike_density' in w:
        opportunities = (2 * ds.cfg.hidden_width + 21) * (w['window_count'] * ds.cfg.window_ms if ds.cfg.rate else w['effective_duration_ms'])
        summary['spike_density_percent'] = float(100 * (w['hidden1_spikes'] + w['hidden2_spikes'] + w['output_spikes']).sum() / opportunities.sum())
    else:
        summary['spike_density_percent'] = None
        summary['workload_means'].update(hidden_synaptic_accumulations=None, input_synaptic_accumulations=None, event_synaptic_accumulations=None, hidden1_spikes=None, hidden2_spikes=None, output_spikes=None)
    try:
        summary['evaluation_triton_version'] = importlib.metadata.version('triton')
    except importlib.metadata.PackageNotFoundError:
        summary['evaluation_triton_version'] = None
    if measure_throughput:
        summary['throughput'] = throughput(model, ds, eligible, device)
    from pathlib import Path
    output_dir = Path(output_dir)
    atomic_npz(output_dir / f'{partition}.npz', compressed=True, **payload)
    atomic_json(output_dir / f'{partition}.json', summary)
    return summary
