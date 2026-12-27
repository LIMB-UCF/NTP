"""
Encode packed analog tactile trials and save spike trains with first-spike information.
"""
import json
import numpy as np
from ntp.constants import ENCODER, SCHEMA
from ntp.data.storage import Packed, atomic_npz
from ntp.data.first_spike import first_spike_info
from .izhikevich import izhikevich_encoding, resample_unique

def encode_trial(signals, timestamps):
    """Resample nine tactile channels at the configured frequency and encode them into spikes."""
    duration = float(timestamps.max())
    steps = int(round(duration * ENCODER['target_hz']))
    if steps <= 0:
        raise ValueError('Zero-duration trial')
    target = np.linspace(0.0, duration, num=steps, endpoint=True)
    current = np.vstack([resample_unique(signals[:, c], timestamps, target) for c in range(9)]).T
    return izhikevich_encoding(current)

def encode_dataset(source, output, perturb=None, perturbation_metadata=None, base_spikes=None, perturb_indices=None):
    """Encode packed trials, optionally perturb selected signals, and save spikes and first-spike metadata."""
    data = Packed(source, 'processed')
    base = Packed(base_spikes) if base_spikes else None
    selected = set(map(int, perturb_indices)) if perturb_indices is not None else None
    if base is not None and (str(base.source_sha256) != data.digest or not np.array_equal(base.sample_ids, data.sample_ids)):
        raise ValueError('Clean encoded source mismatch')
    if selected is not None and base is None:
        raise ValueError('Selective encoding requires a clean base archive')
    seq = []
    offsets = [0]
    first = []
    cut = []
    elig = []
    for i in range(data.n):
        sl = data.trial(i)
        signal = data.signals[sl]
        if selected is not None and i not in selected:
            spikes = base.spikes[base.trial(i)]
            f = base.first_spike_times[i]
            c = int(base.first_spike_cutoffs[i])
            e = bool(base.first_spike_eligible[i])
        else:
            if perturb is not None:
                signal = perturb(signal, i)
            spikes = encode_trial(signal, data.timestamps[sl])
            f, c, e = first_spike_info(spikes)
        seq.append(spikes)
        offsets.append(offsets[-1] + len(spikes))
        first.append(f)
        cut.append(c)
        elig.append(e)
        if (i + 1) % 1000 == 0:
            print(f'Encoded {i + 1}/{data.n}', flush=True)
    atomic_npz(output, compressed=True, schema_version=SCHEMA, spikes=np.concatenate(seq), offsets=np.array(offsets, np.int64), lengths=np.diff(offsets), first_spike_times=np.array(first, np.int32), first_spike_cutoffs=np.array(cut, np.int32), first_spike_eligible=np.array(elig, bool), encoder_json=json.dumps(ENCODER, sort_keys=True), source_sha256=data.digest, analog_lengths=np.diff(data.offsets), perturbation_json=json.dumps(perturbation_metadata or {}, sort_keys=True), **data.metadata())
    print(f'Encoded {data.n} trials; FS eligible {np.mean(elig):.2%}; output {output}')
