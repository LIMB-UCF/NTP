"""Logical batches of trials; microbatches never split a trial or change loss normalization."""
import numpy as np
import torch

def logical_batches(ids, batch_size, shuffle=False, generator=None, drop_last=False):
    """Yield optionally shuffled batches of trial indices, with optional last-batch dropping."""
    ids = np.asarray(ids)
    if shuffle:
        ids = ids[torch.randperm(len(ids), generator=generator).numpy()]
    for a in range(0, len(ids), batch_size):
        b = ids[a:a + batch_size]
        if len(b) == batch_size or not drop_last:
            yield b

def budget_groups(ds, ids, budget):
    """Divide a trial batch using an approximate activation budget without splitting individual trials."""
    c = ds.cfg
    width = c.hidden_width
    cur = []
    total = 0
    longest = 0
    for i in ids:
        n = ds.count(i)
        m = max(longest, n)
        if c.rate:
            work = (total + n) * (c.window_ms if c.model == 'snn' else 1) * (2 * width + 21)
        else:
            work = m * (len(cur) + 1) * (2 * width + 21) * (3 if c.model == 'gru' else 1)
        if cur and work > budget:
            yield np.asarray(cur, np.int64)
            cur = []
            total = 0
            longest = 0
        cur.append(i)
        total += n
        longest = max(longest, n)
    if cur:
        yield np.asarray(cur, np.int64)

def microbatches(ds, ids, budget):
    """Partition an unchanged logical batch by the selected memory and execution cost strategy."""
    ids = np.asarray(ids, np.int64)
    c = ds.cfg
    if c.microbatch_strategy == 'original':
        yield from budget_groups(ds, ids, budget)
        return
    sizes = np.array([ds.count(i) for i in ids], dtype=np.int64)
    order = np.argsort(sizes, kind='stable')
    ids, sizes = (ids[order], sizes[order])
    if c.microbatch_strategy == 'sorted' or c.rate:
        yield from budget_groups(ds, ids, budget)
        return
    n = len(ids)
    factor = (2 * c.hidden_width + 21) * (3 if c.model == 'gru' else 1)
    cost = [0.0] + [float('inf')] * n
    parent = [0] * (n + 1)
    for end in range(1, n + 1):
        longest = int(sizes[end - 1])
        for start in range(end - 1, -1, -1):
            size = end - start
            if size > 1 and longest * size * factor > budget:
                break
            value = cost[start] + longest * (1 + size / c.microbatch_balance)
            if value < cost[end]:
                cost[end], parent[end] = (value, start)
    groups = []
    end = n
    while end:
        start = parent[end]
        groups.append(ids[start:end])
        end = start
    yield from reversed(groups)

def restore_order(requested, executed):
    """Return positions that restore sorted or regrouped outputs to the original trial-index order."""
    requested = np.asarray(requested, np.int64)
    executed = np.asarray(executed, np.int64)
    positions = {int(i): j for j, i in enumerate(executed)}
    if len(positions) != len(executed) or len(requested) != len(executed) or set(positions) != set(requested) or (len(set(requested)) != len(requested)):
        raise ValueError('Evaluation trial membership or uniqueness changed during microbatching')
    return np.array([positions[int(i)] for i in requested], np.int64)

def collate(ds, ids, device):
    """Construct rate-window or padded time-major tensors, lengths, labels, and window counts on the device."""
    lengths = torch.as_tensor(ds.lengths[ids], dtype=torch.long, device=device)
    labels = torch.as_tensor(ds.data.labels[ids], dtype=torch.long, device=device)
    if ds.cfg.rate:
        xs = [ds.input(i) for i in ids]
        counts = torch.as_tensor([len(x) for x in xs], device=device, dtype=torch.long)
        x = torch.from_numpy(np.concatenate(xs)).to(device=device, dtype=torch.float32)
    else:
        counts = None
        arr = np.zeros((int(max(ds.lengths[ids])), len(ids), 9), np.uint8)
        for j, i in enumerate(ids):
            arr[:ds.lengths[i], j] = ds.input(i)
        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    return (x, lengths, labels, counts)

def forward_trials(model, ds, ids, device, instrument=False):
    """Evaluate a batch and aggregate window outputs and optional spike counts by trial."""
    x, lengths, y, counts = collate(ds, ids, device)
    out, activity = model(x, lengths, instrument=instrument)
    if counts is not None:
        out = torch.segment_reduce(out, 'mean', lengths=counts)
        if activity is not None:
            activity = torch.segment_reduce(activity, 'sum', lengths=counts)
    return (out, activity, lengths, y, x.shape[0] if counts is None else None)
