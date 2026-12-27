"""Summarize retained sampling rates, recording durations and first-spike coverage."""

import argparse
import json
from pathlib import Path

import numpy as np


def rate_statistics(rates):
    """Describe the distribution of per-trial sample rates, giving each trial equal weight."""
    values = rates[np.isfinite(rates)]
    stats = {"trials": int(rates.size), "valid": int(values.size), "excluded": int(rates.size - values.size)}
    if values.size:
        bounds = np.percentile(values, [0, 25, 50, 75, 100])
        stats.update(zip(("min_hz", "q1_hz", "median_hz", "q3_hz", "max_hz"), map(float, bounds)))
        stats["mean_hz"] = float(values.mean())
        stats["sample_sd_hz"] = float(values.std(ddof=1)) if values.size > 1 else None
    return stats


def sampling_summary(timestamps, offsets, speeds):
    """Calculate retained samples per second within each segmented trial before interpolation."""
    times = np.asarray(timestamps, dtype=np.float64)
    edges = np.asarray(offsets)
    speeds = np.asarray(speeds)
    if times.ndim != 1 or speeds.ndim != 1 or speeds.size == 0:
        raise ValueError("Expected one-dimensional timestamps and a speed per trial.")
    if edges.shape != (speeds.size + 1,) or edges.dtype.kind not in "iu":
        raise ValueError("Expected one integer offset per trial and a final boundary.")
    if edges[0] != 0 or edges[-1] != len(times) or np.any(edges[1:] < edges[:-1]):
        raise ValueError("Invalid trial boundaries.")
    rates = np.full(speeds.size, np.nan)
    duplicate_rows = np.zeros(speeds.size, dtype=np.int64)
    unique_rates = rates.copy()
    excluded = dict(too_short=0, nonfinite=0, nonpositive_span=0, decreasing=0)
    for i, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
        t = times[start:stop]
        if t.size < 2:
            excluded["too_short"] += 1
        elif not np.isfinite(t).all():
            excluded["nonfinite"] += 1
        elif t[-1] <= t[0]:
            excluded["nonpositive_span"] += 1
        elif np.any(t[1:] < t[:-1]):
            excluded["decreasing"] += 1
        else:
            rates[i] = (t.size - 1) / (t[-1] - t[0])
            duplicate_rows[i] = np.count_nonzero(t[1:] == t[:-1])
            unique_rates[i] = (t.size - 1 - duplicate_rows[i]) / (t[-1] - t[0])
    return {
        "method": "Per trial (N-1)/(last-first), timestamps in seconds before interpolation. "
                  "Equal timestamps count as retained rows. Distinct rates count one row per timestamp, as in encoder interpolation.",
        "overall": rate_statistics(rates),
        "by_speed_mm_s": {str(speed): rate_statistics(rates[speeds == speed]) for speed in np.unique(speeds)},
        "excluded_trials_by_reason": excluded,
        "valid_trials_with_repeated_timestamps": int(np.count_nonzero(duplicate_rows)),
        "extra_rows_at_repeated_timestamps": int(duplicate_rows.sum()),
        "distinct_timestamps": rate_statistics(unique_rates),
        "distinct_by_speed_mm_s": {
            str(speed): rate_statistics(unique_rates[speeds == speed]) for speed in np.unique(speeds)
        },
    }


def response_summary(codes, first_times):
    """Count trials with no spike at each recorded channel and with all nine channels responsive."""
    codes = np.asarray(codes).astype(str)
    first = np.asarray(first_times)
    if first.shape != (len(codes), 9) or first.dtype.kind != "i" or (first < -1).any():
        raise ValueError("Expected nine signed first-spike indices per trial, with -1 for silence.")
    rows = {}
    for code in np.unique(codes):
        silent = first[codes == code] == -1
        rows[code] = dict(trials=len(silent), eligible=int((~silent.any(axis=1)).sum()),
                          silent_by_channel_1_to_9=silent.sum(axis=0).tolist(),
                          only_silent_channel_1_to_9=(silent & (silent.sum(axis=1) == 1)[:, None]).sum(axis=0).tolist())
    return rows


def compact_summary(processed, spikes=None):
    """Read timing and optional channel metadata without loading voltage or spike matrices."""
    with np.load(processed, allow_pickle=False) as data:
        ids = data["sample_ids"]
        offsets = data["offsets"]
        if len(ids) != len(offsets) - 1 or np.unique(ids).size != len(ids):
            raise ValueError("Missing or duplicate trial IDs.")
        result = dict(trials=len(ids), processed_rows=int(offsets[-1]),
                      sampling=sampling_summary(data["timestamps"], offsets, data["speeds"]))
        if spikes is not None:
            with np.load(spikes, allow_pickle=False) as encoded:
                for key in ("sample_ids", "texture_codes", "speeds"):
                    if not np.array_equal(data[key], encoded[key]):
                        raise ValueError(f"Mismatched {key} in processed and spike archives.")
                if "analog_lengths" in encoded and not np.array_equal(np.diff(offsets), encoded["analog_lengths"]):
                    raise ValueError("Mismatched analog trial lengths.")
                result["responses_by_texture"] = response_summary(data["texture_codes"], encoded["first_spike_times"])
                result["eligible"] = sum(row["eligible"] for row in result["responses_by_texture"].values())
    return result


def dataset_summary(processed, spikes):
    """Preserve the packed dataset summary and add acquisition timing and channel response statistics."""
    from ntp.data.storage import Packed

    data = Packed(processed, "processed")
    encoded = Packed(spikes)
    if not np.array_equal(data.sample_ids, encoded.sample_ids):
        raise ValueError("Dataset mismatch")
    return dict(
        trials=data.n, processed_rows=len(data.signals),
        segmented_hours=float(sum(data.timestamps[data.trial(i)].max() for i in range(data.n)) / 3600),
        encoded_hours=float(encoded.lengths.sum() / 3_600_000),
        eligible=int(encoded.first_spike_eligible.sum()), eligibility=float(encoded.first_spike_eligible.mean()),
        source_sha256=data.digest, spikes_sha256=encoded.digest,
        note="Raw acquisition and machine-operating hours cannot be inferred from segmented recordings.",
        sampling=sampling_summary(data.timestamps, data.offsets, data.speeds),
        responses_by_texture=response_summary(encoded.texture_codes, encoded.first_spike_times),
    )


def main():
    """Write the full dataset summary or calculate sampling rates from the analog archive alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed.npz"))
    parser.add_argument("--spikes", type=Path, default=Path("data/spikes.npz"))
    parser.add_argument("--sampling-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sampling_only:
        report = compact_summary(args.processed)
        default = "results/summaries/sampling.json"
    else:
        report = dataset_summary(args.processed, args.spikes)
        default = "results/summaries/dataset.json"
    output = args.output or Path(default)
    if output.resolve() in {args.processed.resolve(), args.spikes.resolve()}:
        parser.error("Choose a report path different from the input archives.")
    from ntp.data.storage import atomic_json

    atomic_json(output, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
