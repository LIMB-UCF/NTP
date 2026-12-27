"""Synthetic perturbations before encoding; additive scale fitted only on training trials."""
import numpy as np

def training_scale(data, ids):
    """Calculate channel-wise population standard deviations using only the specified training trials."""
    total = np.zeros(9)
    ss = np.zeros(9)
    n = 0
    for i in ids:
        x = data.signals[data.trial(i)]
        total += x.sum(0)
        ss += (x * x).sum(0)
        n += len(x)
    return np.sqrt(np.maximum(0, ss / n - (total / n) ** 2))

def perturbation(mode, p, seed, scale=None):
    """Construct a reproducible per-trial pointwise, gain, or baseline-offset perturbation."""
    if mode not in ('pointwise', 'gain', 'offset') or p < 0:
        raise ValueError('Invalid perturbation')
    if mode == 'offset' and scale is None:
        raise ValueError('Offset requires train-only scale')

    def apply(x, i):
        """Apply the selected perturbation using a random generator seeded by trial index."""
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(i)]))
        if mode == 'pointwise':
            return x * (1 + rng.uniform(-p, p, x.shape))
        if mode == 'gain':
            return x * (1 + rng.uniform(-p, p, (1, 9)))
        return x + rng.uniform(-p, p, (1, 9)) * scale
    return apply
