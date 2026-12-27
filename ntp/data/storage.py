"""Portable packed archives. All generated archives are pickle-free."""
import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
from ntp.constants import TEXTURES, SPEEDS, PSEUDO_FORCES, SCHEMA
META = ('sample_ids', 'texture_codes', 'labels', 'speeds', 'pseudo_forces', 'trial_numbers')

def sha256(path):
    """Return the SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_npz(path, compressed=False, **arrays):
    """Write an optionally compressed NPZ archive through an atomic file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.npz')
    os.close(fd)
    try:
        (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def atomic_json(path, data):
    """Write a JSON document through an atomic file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def sample_id(texture, speed, pseudo_force, trial):
    """Construct a stable trial identifier from texture, speed, pseudo-force, and repetition."""
    return f'texture-{texture}_speed-{int(speed)}mmps_pseudo-force-{float(pseudo_force):.1f}mm_trial-{int(trial):03d}'

class Packed:
    """In-memory packed analog or spike dataset with validated metadata and trial boundaries."""

    def __init__(self, path, kind='spikes'):
        """Load an archive without pickle and validate its schema, conditions, offsets, and first-spike metadata."""
        self.path = Path(path)
        self.digest = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files}
        self.__dict__.update(self.arrays)
        if int(self.schema_version) != SCHEMA:
            raise ValueError('Unsupported archive schema')
        n = len(self.labels)
        self.n = n
        if any((len(self.arrays[k]) != n for k in META)):
            raise ValueError('Metadata length mismatch')
        if len(set(self.sample_ids.tolist())) != n:
            raise ValueError('Duplicate trial IDs')
        data = self.spikes if kind == 'spikes' else self.signals
        if self.offsets.shape != (n + 1,) or self.offsets[0] != 0 or self.offsets[-1] != len(data) or np.any(np.diff(self.offsets) <= 0):
            raise ValueError('Invalid offsets')
        if data.ndim != 2 or data.shape[1] != 9:
            raise ValueError('Expected nine channels')
        if np.any(self.labels < 0) or np.any(self.labels >= 21) or (not np.array_equal(np.asarray(TEXTURES)[self.labels], self.texture_codes)):
            raise ValueError('Invalid labels')
        if not np.isin(self.speeds, SPEEDS).all() or not np.isin(self.pseudo_forces, PSEUDO_FORCES).all():
            raise ValueError('Invalid conditions')
        if kind == 'spikes':
            if data.dtype != np.uint8 or data.max() > 1:
                raise ValueError('Expected binary uint8 spikes')
            if not np.array_equal(self.lengths, np.diff(self.offsets)):
                raise ValueError('Length mismatch')
            if self.first_spike_times.shape != (n, 9) or not np.array_equal(self.first_spike_eligible, (self.first_spike_times >= 0).all(1)):
                raise ValueError('Invalid first-spike metadata')
            expected = np.where(self.first_spike_eligible, self.first_spike_times.max(1) + 1, -1)
            if not np.array_equal(expected, self.first_spike_cutoffs) or np.any(expected > self.lengths):
                raise ValueError('Invalid first-spike cutoffs')
        elif len(self.timestamps) != len(data) or len(self.load_cell) != len(data):
            raise ValueError('Analog array length mismatch')

    def trial(self, i):
        """Return the slice selecting one trial in the concatenated arrays."""
        a, b = self.offsets[i:i + 2]
        return slice(int(a), int(b))

    def metadata(self):
        """Return the shared per-trial metadata arrays."""
        return {k: self.arrays[k] for k in META}
