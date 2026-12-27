"""Summarize saved inference experiments, deadline decisions, and perturbation coverage without training."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


GRID = {
    "pointwise": (0.10, 0.15, 0.20, 0.25),
    "gain": (0.10, 0.25),
    "offset": (0.10, 0.25),
}
THRESHOLDS = (90, 95, 99)
TAG = re.compile(r"^(pointwise|gain|offset)_magnitude-([0-9.eE+-]+)_noise-seed-(\d+)_")


def read_json(path):
    """Read a saved JSON result."""
    return json.loads(path.read_text())


def first_deadline(deadlines, mask):
    """Find the earliest deadline satisfying a Boolean condition, or return NaN."""
    hits = np.flatnonzero(mask)
    return int(deadlines[hits[0]]) if hits.size else np.nan


def summarize_prefix(run, meta, clean, curve_rows, threshold_rows):
    """Export existing prefix curves and compare their terminal accuracies against saved test results."""
    for population, name, expected in (
        ("fs_eligible", "latency_eligible.npz", clean["eligible_accuracy"]),
        ("all_requested", "latency_all.npz", clean["accuracy"]),
    ):
        path = run / name
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            deadlines = data["deadlines_ms"]
            accuracy = data["accuracy_with_abstention"]
            coverage = data["coverage"]
            if len(deadlines) != len(accuracy) or np.any(np.diff(deadlines) <= 0):
                raise ValueError(f"Invalid deadline curve: {path}")
            n = int(data["eligible_trials"])
            expected_n = clean["eligible_count"] if population == "fs_eligible" else clean["requested"]
            if n != expected_n:
                raise ValueError(f"Deadline population mismatch: {path}: {n} != {expected_n}")
            for i, deadline in enumerate(deadlines):
                curve_rows.append(dict(meta, population=population,
                    deadline_ms=int(deadline), requested=n,
                    decision_coverage=float(coverage[i]),
                    accuracy_with_abstention=float(accuracy[i]),
                    conditional_accuracy=float(data["conditional_accuracy"][i])))
            row = dict(meta, population=population, n=n,
                terminal_deadline_ms=int(deadlines[-1]),
                terminal_accuracy=float(accuracy[-1]),
                expected_accuracy=expected,
                terminal_difference_pp=float(accuracy[-1] - expected),
                terminal_coverage=float(coverage[-1]))
            for threshold in THRESHOLDS:
                passed = accuracy >= threshold
                sustained = np.logical_and.accumulate(passed[::-1])[::-1]
                row[f"first_{threshold}_ms"] = first_deadline(deadlines, passed)
                row[f"sustained_{threshold}_ms"] = first_deadline(deadlines, sustained)
            threshold_rows.append(row)


def summarize_final(run, meta, clean, rows, step_ms):
    """Calculate final-decision accuracy and coverage at deadlines using completed input lengths."""
    with np.load(run / "test.npz", allow_pickle=False) as z:
        durations = z["effective_duration_ms"]
        correct = z["labels"] == z["predictions"]
        eligible = z["first_spike_eligible"].astype(bool)
        original = z["original_duration_ms"]
        deadlines = np.arange(step_ms, int(np.ceil(original.max() / step_ms)) * step_ms + 1, step_ms)
        if len(durations) != clean["evaluated"] or int(eligible.sum()) != clean["eligible_count"]:
            raise ValueError(f"Test population mismatch: {run}")
        for population, mask, n in (
            ("all_requested", np.ones(len(correct), dtype=bool), clean["requested"]),
            ("fs_eligible", eligible, clean["eligible_count"]),
        ):
            for deadline in deadlines:
                available = mask & (durations <= deadline)
                decided = int(available.sum())
                right = int((available & correct).sum())
                rows.append(dict(meta, population=population,
                    deadline_ms=int(deadline), requested=n, decisions=decided,
                    correct=right, decision_coverage=decided/n,
                    accuracy_with_abstention=100*right/n,
                    conditional_accuracy=100*right/decided if decided else np.nan))


def summarize_noise(run, meta, clean, rows):
    """Export perturbed accuracy, coverage, and paired clean-versus-perturbed eligibility statistics."""
    completed = set()
    for result_path in sorted((run / "perturbations").glob("*/test.json")):
        match = TAG.match(result_path.parent.name)
        if not match:
            print(f"Unrecognized perturbation tag: {result_path.parent}")
            continue
        mode, magnitude, noise_seed = match[1], float(match[2]), int(match[3])
        perturbed = read_json(result_path)
        if clean["requested"] != perturbed["requested"]:
            raise ValueError(f"Requested test counts differ: {result_path}")
        matched_path = result_path.parent / "matched_eligibility.json"
        matched = read_json(matched_path) if matched_path.is_file() else {}
        n = matched.get("n")
        clean_matched = matched.get("clean_accuracy")
        perturbed_matched = matched.get("perturbed_accuracy")
        rows.append(dict(meta, mode=mode, magnitude=magnitude,
            noise_seed=noise_seed, perturbation_tag=result_path.parent.name,
            requested=clean["requested"], clean_evaluated=clean["evaluated"],
            perturbed_evaluated=perturbed["evaluated"],
            clean_coverage=clean["coverage"], perturbed_coverage=perturbed["coverage"],
            clean_eligibility=clean["eligibility"], perturbed_eligibility=perturbed["eligibility"],
            clean_accuracy=clean["accuracy"], perturbed_accuracy=perturbed["accuracy"],
            accuracy_change_pp=perturbed["accuracy"]-clean["accuracy"],
            clean_accuracy_including_abstentions=clean["accuracy"]*clean["coverage"],
            perturbed_accuracy_including_abstentions=perturbed["accuracy"]*perturbed["coverage"],
            common_eligible_n=n, common_clean_accuracy=clean_matched,
            common_perturbed_accuracy=perturbed_matched,
            common_accuracy_change_pp=perturbed_matched-clean_matched
                if clean_matched is not None and perturbed_matched is not None else np.nan))
        if matched and result_path.with_suffix(".npz").is_file():
            key = (mode, magnitude, noise_seed)
            if key in completed:
                raise ValueError(f"Duplicate perturbation result for {run}: {key}")
            completed.add(key)
    return completed


def main():
    """Read standard repeated-run results and write independent CSV summaries and a missing-noise queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/summaries/repeated.csv"))
    parser.add_argument("--runs-root", type=Path, default=Path("results/runs"))
    parser.add_argument("--output", type=Path, default=Path("results/summaries/secondary"))
    parser.add_argument("--step-ms", type=int, default=25)
    parser.add_argument("--noise-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    if args.step_ms <= 0:
        parser.error("--step-ms must be positive")
    table = pd.read_csv(args.summary)
    if table.run_id.duplicated().any() or not table.split_kind.eq("standard").all():
        raise ValueError("Expected unique standard repeated runs")
    seed_zero = table[table.seed == 0]
    if len(seed_zero) != 8 or len(seed_zero.groupby(["model", "input_duration"])) != 8:
        raise ValueError("Expected eight distinct seed-0 model/input configurations")
    args.output.mkdir(parents=True, exist_ok=True)
    curves, thresholds, final, noise, transfer = [], [], [], [], []
    complete_by_run = {}
    for row in table.itertuples(index=False):
        run = args.runs_root / row.run_id
        meta = dict(run_id=row.run_id, model=row.model,
            input_duration=row.input_duration, seed=row.seed)
        clean = read_json(run / "test.json")
        if not np.isclose(clean["accuracy"], row.accuracy, rtol=0, atol=1e-6):
            raise ValueError(f"Test accuracy disagrees with repeated summary: {run}")
        summarize_prefix(run, meta, clean, curves, thresholds)
        summarize_final(run, meta, clean, final, args.step_ms)
        completed = summarize_noise(run, meta, clean, noise)
        if row.seed == 0:
            complete_by_run[row.run_id] = completed
        path = run / "first_spike_input" / "test.json"
        if path.exists() and row.input_duration == "full":
            fs = read_json(path)
            target = table[(table.model == row.model) & (table.seed == row.seed)
                & (table.input_duration == "first_spike")]
            if len(target) != 1:
                raise ValueError(f"Missing or duplicate FS counterpart: {run}")
            transfer.append(dict(meta, requested=fs["requested"], evaluated=fs["evaluated"],
                coverage=fs["coverage"], full_trained_full_eligible_accuracy=clean["eligible_accuracy"],
                full_trained_fs_accuracy=fs["accuracy"],
                fs_trained_fs_accuracy=float(target.iloc[0].accuracy),
                fs_training_advantage_pp=float(target.iloc[0].accuracy)-fs["accuracy"]))
    expected = {(mode, magnitude, seed) for mode, magnitudes in GRID.items()
        for magnitude in magnitudes for seed in args.noise_seeds}
    inventory = []
    missing = []
    for mode, magnitude, seed in sorted(expected):
        absent = [run for run, done in complete_by_run.items() if (mode, magnitude, seed) not in done]
        inventory.append(dict(mode=mode, magnitude=magnitude, noise_seed=seed,
            completed_models=8-len(absent), expected_models=8, missing_runs=";".join(absent)))
        if absent:
            missing.append(f"{mode}\t{magnitude}\t{seed}\n")
    for name, rows in (
        ("prefix_curves", curves), ("prefix_thresholds", thresholds),
        ("completed_decisions", final), ("perturbations", noise),
        ("first_spike_transfer", transfer),
        ("perturbation_inventory", inventory),
    ):
        if rows:
            pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)
            print(f"{name}: {len(rows)} rows")
        else:
            print(f"{name}: no saved results found")
    (args.output / "noise_missing.tsv").write_text("".join(missing))
    for row in thresholds:
        if abs(row["terminal_difference_pp"]) > 1e-6 or row["terminal_coverage"] < 1:
            print(f"CHECK endpoint: {row['run_id']} {row['population']} "
                f"delta={row['terminal_difference_pp']:.6g} pp coverage={row['terminal_coverage']:.6g}")
    print(f"Missing seed-0 perturbation conditions: {len(missing)}/{len(expected)}")
    print(f"Summaries: {args.output}")


if __name__ == "__main__":
    main()
