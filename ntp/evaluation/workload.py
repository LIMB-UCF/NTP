"""Estimate per-trial operation counts for input preparation and classification."""
import numpy as np

def per_trial(ds, ids, layer_counts, padded_steps):
    """Estimate per-trial encoder, representation, and classifier arithmetic and spike activity, distinguishing full and effective durations."""
    cfg = ds.cfg
    h = cfg.hidden_width
    d = ds.data
    l = ds.lengths[ids].astype(np.int64)
    k = np.array([ds.count(i) for i in ids], np.int64) if cfg.rate else np.zeros(len(ids), np.int64)
    steps = k * cfg.window_ms if cfg.rate else l
    input_spikes = np.array([ds.spikes(i).sum(dtype=np.int64) for i in ids], np.int64)
    r = dict(original_duration_ms=d.lengths[ids], effective_duration_ms=l, first_spike_eligible=d.first_spike_eligible[ids], window_count=k, input_spikes=input_spikes)
    full_spikes = np.array([d.spikes[d.trial(i)].sum(dtype=np.int64) for i in ids], np.int64)
    r.update(encoder_multiplies_full=8 * 9 * d.lengths[ids], encoder_adds_full=7 * 9 * d.lengths[ids] + full_spikes, encoder_threshold_comparisons_full=9 * d.lengths[ids], resample_arithmetic_full=5 * 9 * d.lengths[ids], resample_arithmetic_effective=5 * 9 * l, analog_samples_full=d.analog_lengths[ids], encoder_updates_full=9 * d.lengths[ids], encoder_updates_effective=9 * l, resample_values_full=9 * d.lengths[ids], resample_values_effective=9 * l, encoder_multiplies_effective=8 * 9 * l, encoder_adds_effective=7 * 9 * l + input_spikes, encoder_threshold_comparisons_effective=9 * l)
    if cfg.rate:
        r.update(rate_prefix_adds=9 * l, rate_window_subtracts=9 * k, rate_window_divides=9 * k)
    else:
        r.update(rate_prefix_adds=np.zeros_like(l), rate_window_subtracts=np.zeros_like(l), rate_window_divides=np.zeros_like(l))
    if cfg.model == 'ann':
        r.update(dense_input_macs=9 * h * k, dense_hidden_output_macs=(h * h + 21 * h) * k, valid_dense_macs=(h * h + 30 * h) * k, dense_bias_adds=(2 * h + 21) * k, activation_updates=2 * h * k, output_aggregation_adds=21 * np.maximum(0, k - 1), output_aggregation_divides=21 * np.ones_like(k))
    elif cfg.model == 'gru':
        p = np.asarray(padded_steps, np.int64)
        pooled = cfg.gru_readout == 'mean_hidden'
        readout = np.ones_like(l) if pooled else p
        valid_readout = np.ones_like(l) if pooled else l
        features = h if pooled else 21
        r.update(dense_input_macs=27 * h * p, dense_hidden_output_macs=9 * h * h * p + 21 * h * readout, valid_dense_macs=(9 * h * h + 27 * h) * l + 21 * h * valid_readout, dense_bias_adds=12 * h * p + 21 * readout, gru_hidden_updates=2 * h * p, gru_valid_hidden_updates=2 * h * l, gru_sigmoid_evaluations=4 * h * p, gru_tanh_evaluations=2 * h * p, gru_gate_multiplies=6 * h * p, gru_gate_adds=10 * h * p, output_aggregation_adds=features * np.maximum(0, l - 1), output_aggregation_divides=features * np.ones_like(l))
    else:
        p = steps if cfg.rate else np.asarray(padded_steps, np.int64)
        dense_in = 9 * h * (k if cfg.rate and cfg.precompute_input else p)
        valid_in = 9 * h * (k if cfg.rate and cfg.precompute_input else steps)
        r.update(dense_input_macs=dense_in, dense_hidden_output_macs=(h * h + 21 * h) * p, valid_dense_macs=valid_in + (h * h + 21 * h) * steps, dense_bias_adds=h * (k if cfg.rate and cfg.precompute_input else p) + (h + 21) * p, lif_updates=(2 * h + 21) * p, lif_valid_updates=(2 * h + 21) * steps, output_aggregation_adds=21 * (steps - (k if cfg.rate else 1) if cfg.spiking_backend != 'reference' else steps) + 21 * (np.maximum(0, k - 1) if cfg.rate else 0), output_aggregation_divides=21 * np.ones_like(l) if cfg.rate else np.zeros_like(l))
        if layer_counts is None:
            raise ValueError('Spiking metrics require instrumented layer counts')
        s = np.rint(layer_counts).astype(np.int64)
        r.update(hidden1_spikes=s[:, 0], hidden2_spikes=s[:, 1], output_spikes=s[:, 2], spike_density=s.sum(1) / ((2 * h + 21) * steps), hidden_synaptic_accumulations=s[:, 0] * h + s[:, 1] * 21, input_synaptic_accumulations=input_spikes * h if not cfg.rate else np.zeros_like(l), event_input_dense_macs=9 * h * k if cfg.rate else np.zeros_like(l))
        r['event_synaptic_accumulations'] = r['hidden_synaptic_accumulations'] + r['input_synaptic_accumulations']
    r['dense_padded_steps'] = np.asarray(padded_steps, np.int64) if not cfg.rate else steps
    if cfg.model == 'gru':
        features = h if cfg.gru_readout == 'mean_hidden' else 21
        r['executed_output_aggregation_adds'] = features * np.maximum(0, r['dense_padded_steps'] - 1)
        r['executed_output_mask_multiplies'] = features * r['dense_padded_steps']
    elif cfg.model == 'tsnn':
        r['executed_output_aggregation_adds'] = 21 * (r['dense_padded_steps'] if cfg.spiking_backend == 'reference' else np.maximum(0, r['dense_padded_steps'] - 1))
        r['executed_output_mask_multiplies'] = 21 * r['dense_padded_steps']
    elif cfg.model == 'snn':
        r['executed_output_aggregation_adds'] = 21 * (steps - (k if cfg.spiking_backend != 'reference' else 0) + np.maximum(0, k - 1))
        r['executed_output_mask_multiplies'] = np.zeros_like(l)
    else:
        r['executed_output_aggregation_adds'] = r['output_aggregation_adds']
        r['executed_output_mask_multiplies'] = np.zeros_like(l)
    r['dense_classifier_macs'] = r['dense_input_macs'] + r['dense_hidden_output_macs']
    return r
