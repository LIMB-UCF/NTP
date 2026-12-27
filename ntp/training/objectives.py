"""
Duration-weighted classification loss and exact and texture-type accuracy counts.
"""
import torch
from torch.nn.functional import cross_entropy
from ntp.constants import TYPE_MAP

def weighted_loss(out, labels, lengths):
    """Return the inverse-duration-weighted cross-entropy sum and weight sum."""
    weights = lengths.float().reciprocal()
    return ((cross_entropy(out, labels, reduction='none') * weights).sum(), weights.sum())

def correctness(out, labels):
    """Return the number of correct texture and texture-type predictions."""
    p = out.argmax(1)
    tm = torch.as_tensor(TYPE_MAP, device=out.device)
    return ((p == labels).sum(), (tm[p] == tm[labels]).sum())
