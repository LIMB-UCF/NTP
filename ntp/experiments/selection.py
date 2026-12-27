"""Select only on validation; experiment job lists explicitly define the candidate pool."""
from pathlib import Path
import json
from ntp.config import Config, identity, code_digest, SELECTION_FIELDS
from ntp.data.storage import sha256, atomic_json

def resolve_jobs(jobfile, root):
    """Locate completed runs by configuration and provenance hashes, and return their summaries."""
    digests = {}
    code = code_digest()
    for raw in json.loads(Path(jobfile).read_text()):
        c = Config.from_dict(raw)
        if c.data not in digests:
            digests[c.data] = sha256(c.data)
        rid, _, full = identity(c, digests[c.data], code)
        p = Path(root) / rid
        if not (p / 'summary.json').exists():
            raise FileNotFoundError(f'Candidate incomplete: {rid}')
        info = json.loads((p / 'config.json').read_text())
        if info['run_sha256'] != full:
            raise ValueError('Run identity mismatch')
        yield (c, p, json.loads((p / 'summary.json').read_text()))

def select(jobfiles, root, output, previous=None):
    """Select standard seed-0 configurations by validation accuracy and then loss, and save the candidate results."""
    winners = {}
    candidates = []
    prior = json.loads(Path(previous).read_text()) if previous else {}
    for jobfile in jobfiles:
        for c, p, s in resolve_jobs(jobfile, root):
            if not c.split.endswith('standard_seed-0.npz') or c.seed != 0:
                raise ValueError('Selection requires standard seed 0')
            key = f'{c.model}:{c.input_duration}'
            v = s['validation']
            rank = (v['accuracy'], -v['loss'])
            result = dict(**{k: getattr(c, k) for k in SELECTION_FIELDS}, validation_accuracy=v['accuracy'], validation_loss=v['loss'], run_id=p.name)
            candidates.append(dict(key=key, **result))
            if key not in winners or rank > winners[key][0]:
                winners[key] = (rank, result)
    prior.update({k: v[1] for k, v in winners.items()})
    atomic_json(output, prior)
    atomic_json(Path(output).with_suffix('.candidates.json'), candidates)
    print(json.dumps(prior, indent=2))
