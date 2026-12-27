"""Generate condition-stratified partitions and store their dataset fingerprints."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from ntp.data.storage import atomic_npz

def create_split(data, seed=0, kind='standard', value=None):
    """Generate a seeded condition-stratified standard split or a held-out contact-condition split."""
    if kind not in ('standard', 'speed', 'pseudo_force', 'combination'):
        raise ValueError('Unknown split kind')
    groups = defaultdict(list)
    for i, k in enumerate(zip(data.texture_codes, data.speeds, data.pseudo_forces)):
        groups[tuple(k)].append(i)
    rng = np.random.default_rng(seed)
    train = []
    val = []
    test = []
    for (tex, speed, force), ids in sorted(groups.items()):
        ids = np.array(sorted(ids, key=lambda i: data.trial_numbers[i]), np.int64)
        held = kind == 'speed' and speed == value or (kind == 'pseudo_force' and force == value) or (kind == 'combination' and (int(speed) // 20 - 1 + int(force * 2)) % 5 == value)
        if held:
            test.extend(ids)
            continue
        if len(ids) < 10:
            raise ValueError('Need >=10 trials per condition for full splits')
        rng.shuffle(ids)
        n = len(ids)
        if kind == 'standard':
            a = round(0.8 * n)
            b = round(0.1 * n)
            train.extend(ids[:a])
            val.extend(ids[a:a + b])
            test.extend(ids[a + b:])
        else:
            a = round(0.9 * n)
            train.extend(ids[:a])
            val.extend(ids[a:])
    result = dict(train=np.array(train, np.int64), val=np.array(val, np.int64), test=np.array(test, np.int64))
    validate(data, result)
    return result

def validate(data, splits, complete=True):
    """Check split indices for valid bounds, disjoint membership, coverage, and nonempty partitions."""
    all_ids = np.concatenate([splits[k] for k in ('train', 'val', 'test')])
    if len(np.unique(all_ids)) != len(all_ids) or np.any(all_ids < 0) or np.any(all_ids >= data.n):
        raise ValueError('Overlapping, duplicate or invalid split indices')
    if complete and len(all_ids) != data.n:
        raise ValueError('Split does not cover dataset')
    if any((len(splits[k]) == 0 for k in ('train', 'val', 'test'))):
        raise ValueError('Empty split')

def save(data, path, splits, seed, kind, value=None, complete=True):
    """Save an immutable split and dataset metadata, or verify an existing matching split."""
    validate(data, splits, complete)
    path = Path(path)
    meta = dict(seed=int(seed), kind=kind, value=value, dataset_sha256=data.digest, complete=complete)
    if path.exists():
        old, om = load(data, path)
        if om != meta or any((not np.array_equal(old[k], splits[k]) for k in old)):
            raise ValueError(f'Immutable split differs: {path}')
        return
    atomic_npz(path, **splits, metadata=json.dumps(meta, sort_keys=True))

def load(data, path):
    """Load and validate a split against its packed dataset fingerprint."""
    with np.load(path, allow_pickle=False) as z:
        splits = {k: z[k] for k in ('train', 'val', 'test')}
        meta = json.loads(str(z['metadata']))
    if meta['dataset_sha256'] != data.digest:
        raise ValueError('Split dataset fingerprint mismatch')
    validate(data, splits, meta['complete'])
    return (splits, meta)
