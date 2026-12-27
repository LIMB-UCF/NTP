"""
Checkpoint serialization and random-state preservation for resumable training.
"""
import os, random, tempfile
from pathlib import Path
import numpy as np
import torch

def save_torch(path, state):
    """Save a PyTorch checkpoint through an atomic file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def load_torch(path, device='cpu', trusted_state=False):
    """Load weights safely or load a trusted full training checkpoint onto the specified device."""
    return torch.load(path, map_location=device, weights_only=not trusted_state)

def rng_state(generator):
    """Capture Python, NumPy, PyTorch, CUDA, and shuffle-generator random states."""
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], shuffle=generator.get_state())

def restore_rng(state, generator):
    """Restore saved random states, including those for available CUDA devices."""
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    generator.set_state(state['shuffle'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        for i, s in enumerate(state['cuda'][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(s.cpu(), i)
