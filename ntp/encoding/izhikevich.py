"""
Izhikevich spike encoding and linear resampling of tactile signals.
"""

import numpy as np
from ntp.constants import ENCODER
A,B,C,D,K,TAU=(ENCODER[k] for k in ("a","b","c","d","k","tau"))

def izhikevich_encoding(current: np.ndarray) -> np.ndarray:
    """Encode input current with the Izhikevich neuron model."""

    time_steps, channels = current.shape

    v = np.full(channels, C)
    u = np.full(channels, B * C)
    spikes = np.zeros((time_steps, channels), dtype=np.uint8)

    for t in range(time_steps):
        dv = TAU * (0.04 * v * v + 5.0 * v + 140.0 - u + K * current[t])
        du = TAU * (A * (B * v - u))

        v += dv
        u += du

        fired = v >= 30.0

        if np.any(fired):
            spikes[t, fired] = 1
            v[fired] = C
            u[fired] += D

    return spikes


def resample_unique(channel: np.ndarray, t_src: np.ndarray, t_target: np.ndarray) -> np.ndarray:
    """Linearly resample one channel after removing duplicate time stamps."""

    t_unique, unique_idx = np.unique(t_src, return_index=True)
    channel_unique = channel[unique_idx]

    if t_unique.size == 1:
        return np.full(t_target.shape, channel_unique[0])

    return np.interp(t_target, t_unique, channel_unique)
