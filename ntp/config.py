"""Resolved training configurations; paths are portable and identity uses content hashes."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, math
from ntp.constants import MODELS, DURATIONS, GRU_WIDTHS, ROOT
from ntp.data.storage import sha256

@dataclass(frozen=True)
class Config:
    """Resolved classifier, input, split, and training settings."""
    model: str = 'snn'
    input_duration: str = 'full'
    hidden_width: int = 1000
    window_ms: int | None = 100
    overlap_percent: int | None = 60
    seed: int = 0
    data: str = 'data/spikes.npz'
    split: str = 'data/splits/standard_seed-0.npz'
    learning_rate: float = 0.0002
    batch_size: int = 128
    min_epochs: int = 10
    max_epochs: int = 200
    early_stopping_patience: int = 10
    lr_patience: int = 3
    lr_factor: float = 0.5
    activation_budget: int = 192000000
    eval_activation_budget: int = 192000000
    drop_last: bool = True
    precompute_input: bool = True
    matmul_precision: str = 'highest'
    deterministic: bool = False
    spiking_backend: str = 'reference'
    microbatch_strategy: str | None = None
    microbatch_balance: float = 32.0
    gru_readout: str = 'mean_hidden'
    gradient_clip_norm: float | None = None

    def __post_init__(self):
        """Validate model, duration, window, and training settings."""
        if self.model not in MODELS or self.input_duration not in DURATIONS:
            raise ValueError('Unknown model or duration')
        if self.model in ('snn', 'ann'):
            if self.window_ms is None or self.overlap_percent is None or (not 0 <= self.overlap_percent < 100) or (self.window_ms <= 0) or self.window_ms * (100 - self.overlap_percent) % 100:
                raise ValueError('Invalid window/overlap; integer stride required')
        elif self.window_ms is not None or self.overlap_percent is not None:
            raise ValueError('Temporal models must have null window and overlap')
        if min(self.hidden_width, self.batch_size, self.activation_budget, self.eval_activation_budget, self.min_epochs, self.early_stopping_patience) <= 0 or self.max_epochs < self.min_epochs or self.learning_rate <= 0:
            raise ValueError('Invalid training settings')
        if self.matmul_precision not in ('highest', 'high', 'medium'):
            raise ValueError('Invalid matmul precision')
        if self.microbatch_strategy is None:
            object.__setattr__(self, 'microbatch_strategy', 'original' if self.model == 'ann' else 'sorted' if self.model == 'snn' else 'cost')
        if self.microbatch_strategy not in ('original', 'sorted', 'cost') or not self.microbatch_balance > 0:
            raise ValueError('Invalid microbatch strategy or cost balance')
        if self.spiking_backend not in ('reference', 'layerwise', 'fused'):
            raise ValueError('Invalid spiking backend')
        if self.model not in ('snn', 'tsnn') and self.spiking_backend != 'reference':
            raise ValueError('Spiking backend applies only to spiking classifiers')
        if self.spiking_backend != 'reference' and (not self.precompute_input):
            raise ValueError('Layer-wise backends require precomputed input projections')
        if self.gru_readout not in ('mean_hidden', 'mean_logits'):
            raise ValueError('Invalid GRU readout')
        if self.gradient_clip_norm is not None:
            if isinstance(self.gradient_clip_norm, bool) or not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0:
                raise ValueError('Gradient clipping norm must be finite and positive')
            if self.model != 'gru':
                raise ValueError('Gradient clipping is enabled only for the GRU training search')

    @property
    def rate(self):
        """Return whether the classifier uses rate-window inputs."""
        return self.model in ('snn', 'ann')

    @property
    def stride_ms(self):
        """Return the window stride in milliseconds, or None for temporal models."""
        return self.window_ms * (100 - self.overlap_percent) // 100 if self.rate else None

    def to_dict(self):
        """Return the resolved configuration as a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Construct a configuration from a dictionary with temporal-model defaults."""
        d = {k: v for k, v in d.items() if k not in ('stride_ms',)}
        if d.get('model') in ('tsnn', 'gru'):
            d.setdefault('window_ms', None)
            d.setdefault('overlap_percent', None)
        return cls(**d)
SELECTION_FIELDS = ('window_ms', 'overlap_percent', 'learning_rate', 'activation_budget', 'eval_activation_budget', 'matmul_precision', 'spiking_backend', 'microbatch_strategy', 'microbatch_balance', 'gru_readout', 'gradient_clip_norm', 'precompute_input', 'batch_size', 'drop_last', 'deterministic', 'min_epochs', 'max_epochs', 'early_stopping_patience', 'lr_patience', 'lr_factor')

def code_digest():
    """Hash the package Python source files and their relative paths."""
    h = hashlib.sha256()
    for p in sorted((ROOT / 'ntp').rglob('*.py')):
        h.update(str(p.relative_to(ROOT)).replace('\\', '/').encode())
        h.update(p.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()

def identity(cfg, data_digest=None, code=None):
    """Return a run identifier and hashes of the configuration, dataset, split membership, and source code."""
    d = cfg.to_dict()
    d.pop('data')
    d.pop('split')
    import numpy as np
    with np.load(cfg.split, allow_pickle=False) as z:
        h = hashlib.sha256()
        for k in ('train', 'val', 'test'):
            h.update(np.asarray(z[k], dtype='<i8').tobytes())
            h.update(b'|')
        h.update(str(z['metadata']).encode())
    provenance = dict(data_sha256=data_digest or sha256(cfg.data), split_sha256=h.hexdigest(), code_sha256=code or code_digest())
    full = hashlib.sha256(json.dumps(dict(config=d, **provenance), sort_keys=True).encode()).hexdigest()
    return (f'{cfg.model}_{cfg.input_duration}_seed-{cfg.seed}_{full[:12]}', provenance, full)
