"""Causal evidence deadlines on prerecorded, already encoded trials.
No rate window is exposed before its end; the final partial window is emitted
only once the trial or the FS cutoff is reached. No claim of live acquisition.
"""
import numpy as np, torch
from ntp.data.batching import logical_batches, microbatches, collate

@torch.no_grad()
def prefix_batch(model, ds, ids, deadlines, device):
    """Return cumulative output scores and prediction availability at specified evidence deadlines."""
    c = ds.cfg
    model.eval()
    x, lengths, y, counts = collate(ds, ids, device)
    deadlines = np.asarray(deadlines)
    n = len(ids)
    scores = np.zeros((len(deadlines), n, 21), np.float32)
    available = np.zeros((len(deadlines), n), bool)
    if c.rate:
        raw, _ = model(x)
        raw = raw.cpu().numpy()
        offset = 0
        for j, i in enumerate(ids):
            k = ds.count(i)
            end = np.minimum(np.arange(k) * c.stride_ms + c.window_ms, ds.lengths[i])
            cum = np.cumsum(raw[offset:offset + k], axis=0)
            offset += k
            num = np.searchsorted(end, deadlines, side='right')
            ok = num > 0
            scores[ok, j] = cum[num[ok] - 1] / num[ok, None]
            available[ok, j] = True
    elif c.model == 'gru':
        h, _ = model.gru(x)
        values = h if c.gru_readout == 'mean_hidden' else model.fc(h)
        mask = torch.arange(x.shape[0], device=device)[:, None] < lengths[None, :]
        cum = (values * mask[:, :, None]).cumsum(0)
        for j, deadline in enumerate(deadlines):
            upto = lengths.clamp(max=int(deadline))
            ix = upto - 1
            values = cum[ix, torch.arange(n, device=device)] / upto[:, None]
            values = model.fc(values) if c.gru_readout == 'mean_hidden' else values
            scores[j] = values.cpu().numpy()
            available[j] = True
    elif c.spiking_backend != 'reference':
        _, _, spikes = model.layer_sequences(x, x.shape[0])
        mask = torch.arange(x.shape[0], device=device)[:, None] < lengths[None, :]
        cum = (spikes * mask.unsqueeze(-1)).cumsum(0)
        for j, deadline in enumerate(deadlines):
            ix = lengths.clamp(max=int(deadline)) - 1
            scores[j] = cum[ix, torch.arange(n, device=device)].cpu().numpy()
            available[j] = True
    else:
        mem = model.reset()
        total = x.new_zeros((n, 21))
        cur = model.fc1(x) if model.precompute else None
        pos = 0
        for t in range(x.shape[0]):
            s, mem = model.step(cur[t] if cur is not None else model.fc1(x[t]), mem)
            total = total + s[2] * (t < lengths)[:, None]
            while pos < len(deadlines) and deadlines[pos] <= t + 1:
                scores[pos] = total.cpu().numpy()
                available[pos] = True
                pos += 1
        while pos < len(deadlines):
            scores[pos] = total.cpu().numpy()
            available[pos] = True
            pos += 1
    return (scores, available)

@torch.no_grad()
def latency_curve(model, ds, ids, deadlines, device):
    """Calculate decision coverage and classification accuracy across evidence deadlines."""
    if not len(deadlines) or min(deadlines) < 1 or list(deadlines) != sorted(set(deadlines)):
        raise ValueError('Positive sorted unique deadlines required')
    ids = ds.eligible(ids)
    correct = np.zeros(len(deadlines), np.int64)
    count = np.zeros_like(correct)
    correct_type = np.zeros_like(correct)
    from ntp.constants import TYPE_MAP
    tm = np.array(TYPE_MAP)
    for batch in logical_batches(ids, ds.cfg.batch_size):
        for micro in microbatches(ds, batch, ds.cfg.eval_activation_budget):
            scores, available = prefix_batch(model, ds, micro, deadlines, device)
            pred = scores.argmax(2)
            y = ds.data.labels[micro]
            correct += ((pred == y[None, :]) & available).sum(1)
            correct_type += ((tm[pred] == tm[y][None, :]) & available).sum(1)
            count += available.sum(1)
    if not len(ids):
        raise ValueError('No eligible trials')
    return dict(deadlines_ms=np.array(deadlines), eligible_trials=len(ids), decisions=count, coverage=count / len(ids), accuracy_with_abstention=100 * correct / len(ids), type_accuracy_with_abstention=100 * correct_type / len(ids), conditional_accuracy=np.divide(100 * correct, count, out=np.full(len(count), np.nan), where=count > 0))
