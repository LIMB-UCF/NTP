"""
Held-out speed and force training for the five base-width classifiers.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


SEED = 0
DEFAULT_MODELS = ("SNN", "tSNN", "FS-SNN", "FS-tSNN", "ANN")
BASE_HIDDEN_SIZE = 1000
HOLDOUTS = (
    ("speed", 3600, "HS3600"),
    ("force", 1.0, "HF1.0"),
)

FILENAME_RE = re.compile(
    r"SpikeTrains\[Texture\((\d{3})\)\]"
    r"\[Speed\((\d+)\)\]"
    r"\[Force\(([0-9.]+)\)\]"
    r"\[Trial\((\d+)\)\]\.npz$"
)


def project_root() -> Path:
    """Return the repository root containing analysis/ and data/."""

    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / "analysis").is_dir() and (parent / "data").is_dir():
            return parent
    raise RuntimeError("Could not locate the project root containing analysis/ and data/.")


def classifier_paths(root: Path) -> dict[str, Path]:
    """Return the expected training-file path for each classifier."""

    classifier_root = root / "analysis" / "classifiers"
    return {
        "SNN": classifier_root / "SNN" / "SNN.py",
        "tSNN": classifier_root / "tSNN" / "tSNN.py",
        "FS-SNN": classifier_root / "FS-SNN" / "FS-SNN.py",
        "FS-tSNN": classifier_root / "FS-tSNN" / "FS-tSNN.py",
        "ANN": classifier_root / "ANN" / "ANN.py",
    }


def gather_spike_files(spike_root: Path) -> list[Path]:
    """Return all matching spike-train files under the spike root."""

    return sorted(
        path
        for path in spike_root.rglob("*.npz")
        if FILENAME_RE.match(path.name)
    )


def parse_spike_filename(path: Path) -> tuple[str, int, float, int]:
    """Return texture, speed, force, and trial parsed from a spike filename."""

    match = FILENAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized spike-train filename: {path.name}")

    texture, speed, force, trial = match.groups()
    return texture, int(speed), float(force), int(trial)


def relative_spike_path(path: Path, spike_root: Path) -> str:
    """Return a spike path relative to data/spike_trains."""

    return str(path.resolve().relative_to(spike_root.resolve()))


def split_seed(split_path: Path) -> int | None:
    """Return the seed stored in a split file, if present."""

    try:
        with np.load(split_path, allow_pickle=True) as data:
            if "seed" not in data:
                return None
            values = np.asarray(data["seed"]).reshape(-1)
            return int(values[0]) if len(values) else None
    except Exception:
        return None


def split_holdout_info(split_path: Path) -> tuple[str | None, str | None]:
    """Return the holdout type and value stored in a split file."""

    try:
        with np.load(split_path, allow_pickle=True) as data:
            holdout_type = None
            holdout_value = None

            if "holdout_type" in data:
                values = np.asarray(data["holdout_type"], dtype=object).reshape(-1)
                if len(values):
                    holdout_type = str(values[0])

            if "holdout_value" in data:
                values = np.asarray(data["holdout_value"], dtype=object).reshape(-1)
                if len(values):
                    holdout_value = str(values[0])

            return holdout_type, holdout_value
    except Exception:
        return None, None


def train_val_counts(n: int) -> tuple[int, int]:
    """Return 90/10 train-validation counts for a non-held-out group."""

    if n < 2:
        raise RuntimeError(f"Need at least two trials for a 90/10 train-validation split, found {n}.")

    n_val = max(1, int(round(0.10 * n)))
    n_train = n - n_val

    if n_train < 1:
        raise RuntimeError(f"Could not create a non-empty training split from {n} trials.")

    return n_train, n_val


def create_holdout_split(
    *,
    spike_root: Path,
    out_path: Path,
    holdout_type: str,
    holdout_value: int | float,
    seed: int,
    strict_100: bool,
) -> None:
    """Create one deterministic held-out-condition split."""

    groups: dict[tuple[str, int, float], list[tuple[int, Path]]] = defaultdict(list)

    for path in gather_spike_files(spike_root):
        texture, speed, force, trial = parse_spike_filename(path)
        groups[(texture, speed, force)].append((trial, path))

    if not groups:
        raise RuntimeError(f"No spike-train files found under {spike_root}.")

    rng = np.random.default_rng(seed)

    train_files: list[str] = []
    val_files: list[str] = []
    test_files: list[str] = []

    train_meta: list[tuple[str, int, float, int]] = []
    val_meta: list[tuple[str, int, float, int]] = []
    test_meta: list[tuple[str, int, float, int]] = []

    for key in sorted(groups.keys(), key=lambda item: (item[0], item[1], item[2])):
        texture, speed, force = key
        items = sorted(groups[key], key=lambda item: item[0])

        if strict_100 and len(items) != 100:
            raise RuntimeError(
                f"Group (Texture{texture}, Speed{speed}, Force{force}) has "
                f"{len(items)} trials, expected 100."
            )

        is_held_out = (
            speed == int(holdout_value)
            if holdout_type == "speed"
            else np.isclose(force, float(holdout_value))
        )

        if is_held_out:
            for trial, path in items:
                test_files.append(relative_spike_path(path, spike_root))
                test_meta.append((texture, speed, force, trial))
            continue

        n_train, n_val = train_val_counts(len(items))
        indices = np.arange(len(items))
        rng.shuffle(indices)

        for index in indices[:n_train]:
            trial, path = items[int(index)]
            train_files.append(relative_spike_path(path, spike_root))
            train_meta.append((texture, speed, force, trial))

        for index in indices[n_train:n_train + n_val]:
            trial, path = items[int(index)]
            val_files.append(relative_spike_path(path, spike_root))
            val_meta.append((texture, speed, force, trial))

    if not test_files:
        raise RuntimeError(
            f"No files matched held-out {holdout_type} value {holdout_value}."
        )

    train_set = set(train_files)
    val_set = set(val_files)
    test_set = set(test_files)

    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise RuntimeError("Generated split sets are not disjoint.")

    if holdout_type == "speed":
        if any(meta[1] == int(holdout_value) for meta in train_meta + val_meta):
            raise RuntimeError("Held-out speed leaked into train or validation data.")
        if any(meta[1] != int(holdout_value) for meta in test_meta):
            raise RuntimeError("Test data contains a speed other than the held-out speed.")
    else:
        if any(np.isclose(meta[2], float(holdout_value)) for meta in train_meta + val_meta):
            raise RuntimeError("Held-out force leaked into train or validation data.")
        if any(not np.isclose(meta[2], float(holdout_value)) for meta in test_meta):
            raise RuntimeError("Test data contains a force other than the held-out force.")

    total = len(train_files) + len(val_files) + len(test_files)

    print(f"Groups found: {len(groups)}")
    print(f"Total files:  {total}")
    print(f"Train: {len(train_files)} ({len(train_files) / total * 100:.2f}%)")
    print(f"Val:   {len(val_files)} ({len(val_files) / total * 100:.2f}%)")
    print(f"Test:  {len(test_files)} ({len(test_files) / total * 100:.2f}%)")
    print(f"Held out {holdout_type}: {holdout_value}")
    print(f"Output: {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        seed=np.asarray([seed], dtype=np.int64),
        spike_root_abs=np.asarray([str(spike_root.resolve())], dtype=object),
        train_files=np.asarray(train_files, dtype=object),
        val_files=np.asarray(val_files, dtype=object),
        test_files=np.asarray(test_files, dtype=object),
        train_meta=np.asarray(train_meta, dtype=object),
        val_meta=np.asarray(val_meta, dtype=object),
        test_meta=np.asarray(test_meta, dtype=object),
        holdout_type=np.asarray([holdout_type], dtype=object),
        holdout_value=np.asarray([str(holdout_value)], dtype=object),
        version=np.asarray(["v1_holdout_90_10_remaining_all_holdout_test"], dtype=object),
    )

    print("Done.")


def create_or_reuse_holdout_split(
    *,
    root: Path,
    holdout_type: str,
    holdout_value: int | float,
    tag: str,
    regenerate: bool,
    strict_100: bool,
) -> Path:
    """Create or reuse a tagged held-out-condition split."""

    split_dir = root / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    tagged_split = split_dir / f"split_{tag}.npz"

    if tagged_split.exists() and not regenerate:
        stored_seed = split_seed(tagged_split)
        stored_type, stored_value = split_holdout_info(tagged_split)

        if stored_seed != SEED:
            raise RuntimeError(
                f"Existing {tagged_split} reports seed {stored_seed!r}, expected {SEED}. "
                "Use --regenerate-splits to replace it."
            )

        if stored_type != holdout_type or stored_value != str(holdout_value):
            raise RuntimeError(
                f"Existing {tagged_split} does not match held-out "
                f"{holdout_type}={holdout_value}. Use --regenerate-splits to replace it."
            )

        print(f"Reusing split: {tagged_split}")
        return tagged_split

    spike_root = root / "data" / "spike_trains"
    if not spike_root.is_dir():
        raise FileNotFoundError(f"Spike-train directory not found: {spike_root}")

    print(
        f"Creating held-out split: {holdout_type}={holdout_value} "
        f"(seed={SEED}) -> {tagged_split}"
    )

    create_holdout_split(
        spike_root=spike_root,
        out_path=tagged_split,
        holdout_type=holdout_type,
        holdout_value=holdout_value,
        seed=SEED,
        strict_100=strict_100,
    )

    return tagged_split


def extract_hidden_sizes(source: str) -> tuple[int, int]:
    """Extract the first H1/H2 integer assignments from a classifier source file."""

    h1_match = re.search(r"(?m)^\s*H1\s*=\s*(\d+)\s*$", source)
    h2_match = re.search(r"(?m)^\s*H2\s*=\s*(\d+)\s*$", source)

    if h1_match is None or h2_match is None:
        raise RuntimeError("Could not locate H1/H2 assignments in classifier source.")

    return int(h1_match.group(1)), int(h2_match.group(1))


def patch_classifier_source(source: str, tag: str) -> str:
    """Return classifier source patched for seed 0 and a holdout output tag."""

    h1, h2 = extract_hidden_sizes(source)
    if h1 != BASE_HIDDEN_SIZE or h2 != BASE_HIDDEN_SIZE:
        raise RuntimeError(
            f"Expected base hidden sizes H1=H2={BASE_HIDDEN_SIZE}, found "
            f"H1={h1}, H2={h2}. holdout.py is restricted to the base-size models."
        )

    patched, seed_count = re.subn(
        r"(?m)^SEED\s*=\s*\d+\s*$",
        f"SEED = {SEED}",
        source,
        count=1,
    )
    if seed_count != 1:
        raise RuntimeError("Expected exactly one top-level SEED assignment in classifier source.")

    run_id_pattern = (
        r"run_id\s*=\s*datetime\.datetime\.now\(\)\.strftime\("
        r"(?P<quote>['\"])%Y%m%d_%H%M%S(?P=quote)\)"
    )
    replacement = (
        'run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") '
        f'+ "_{tag}"'
    )

    patched, run_id_count = re.subn(
        run_id_pattern,
        replacement,
        patched,
        count=1,
    )
    if run_id_count != 1:
        raise RuntimeError(
            "Could not locate the standard run_id timestamp assignment in classifier source."
        )

    return patched


def validate_classifier(path: Path, model_name: str, tag: str) -> None:
    """Check that a classifier can be safely patched for a holdout run."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {model_name} trainer: {path}\n"
            "For ANN, place ANN.py at analysis/classifiers/ANN/ANN.py first."
        )

    source = path.read_text(encoding="utf-8")
    patched = patch_classifier_source(source, tag)
    compile(patched, str(path), "exec")


def validate_requested_models(
    paths: dict[str, Path],
    models: Iterable[str],
) -> None:
    """Validate all requested trainers before starting expensive experiments."""

    for model_name in models:
        for _, _, tag in HOLDOUTS:
            validate_classifier(paths[model_name], model_name, tag)


def run_classifier(
    *,
    root: Path,
    model_name: str,
    source_path: Path,
    holdout_type: str,
    holdout_value: int | float,
    tag: str,
) -> None:
    """Run one classifier from a temporary holdout-tagged copy."""

    source = source_path.read_text(encoding="utf-8")
    patched = patch_classifier_source(source, tag)

    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=f"_{tag}.py",
            prefix="_holdout_",
            dir=source_path.parent,
            delete=False,
        ) as handle:
            handle.write(patched)
            temp_path = Path(handle.name)

        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(SEED)
        env["PYTHONUNBUFFERED"] = "1"

        print("\n" + "=" * 78)
        print(
            f"Training {model_name} | hidden size={BASE_HIDDEN_SIZE} | "
            f"seed={SEED} | held-out {holdout_type}={holdout_value}"
        )
        print(f"Split: data/splits/split_{tag}.npz")
        print(f"Output tag: _{tag}")
        print("=" * 78)

        subprocess.run(
            [sys.executable, str(temp_path)],
            cwd=root,
            env=env,
            check=True,
        )

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def activate_split(tagged_split: Path, active_split: Path) -> None:
    """Copy a tagged split to the standard split.npz path used by the trainers."""

    active_split.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tagged_split, active_split)


def main() -> None:
    """Run the held-out speed and force experiments."""

    parser = argparse.ArgumentParser(
        description=(
            "Train the five base-width classifiers with speed 3600 and force 1.0 "
            "held out in separate experiments."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=DEFAULT_MODELS,
        default=list(DEFAULT_MODELS),
        help="Classifier subset to run (default: all five).",
    )
    parser.add_argument(
        "--regenerate-splits",
        action="store_true",
        help="Regenerate tagged holdout splits even when matching files already exist.",
    )
    parser.add_argument(
        "--strict-100",
        action="store_true",
        help="Require exactly 100 trials in every texture-speed-force group.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later runs if one classifier training run fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate trainers and print the planned runs without creating splits or training.",
    )
    args = parser.parse_args()

    root = project_root()
    paths = classifier_paths(root)

    validate_requested_models(paths, args.models)

    print(f"Project root: {root}")
    print(f"Seed:         {SEED}")
    print(f"Models:       {args.models}")
    print(f"Hidden size:  {BASE_HIDDEN_SIZE}")
    print("Holdouts:")
    print("  speed=3600 -> train/val on all other speeds at 90/10, test on all speed 3600")
    print("  force=1.0  -> train/val on all other forces at 90/10, test on all force 1.0")

    total_runs = len(args.models) * len(HOLDOUTS)

    if args.dry_run:
        print("\nDry run only. Planned experiments:")
        for holdout_type, holdout_value, tag in HOLDOUTS:
            for model_name in args.models:
                source = paths[model_name].read_text(encoding="utf-8")
                patch_classifier_source(source, tag)
                print(
                    f"  model={model_name:<7} holdout={holdout_type}={holdout_value} "
                    f"split=split_{tag}.npz output_tag=_{tag}"
                )
        print(f"\nTotal planned training runs: {total_runs}")
        return

    split_dir = root / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    active_split = split_dir / "split.npz"

    with tempfile.TemporaryDirectory(prefix="ntp_holdout_") as backup_dir_name:
        backup_dir = Path(backup_dir_name)
        backup_split = backup_dir / "split.npz"
        had_active_split = active_split.exists()

        if had_active_split:
            shutil.copy2(active_split, backup_split)

        failures: list[tuple[str, str, str]] = []
        attempted = 0

        try:
            for holdout_type, holdout_value, tag in HOLDOUTS:
                tagged_split = create_or_reuse_holdout_split(
                    root=root,
                    holdout_type=holdout_type,
                    holdout_value=holdout_value,
                    tag=tag,
                    regenerate=args.regenerate_splits,
                    strict_100=args.strict_100,
                )

                activate_split(tagged_split, active_split)

                for model_name in args.models:
                    attempted += 1
                    try:
                        run_classifier(
                            root=root,
                            model_name=model_name,
                            source_path=paths[model_name],
                            holdout_type=holdout_type,
                            holdout_value=holdout_value,
                            tag=tag,
                        )
                    except subprocess.CalledProcessError as exc:
                        failures.append((tag, model_name, f"exit code {exc.returncode}"))
                        if not args.continue_on_error:
                            raise
                    except Exception as exc:
                        failures.append((tag, model_name, str(exc)))
                        if not args.continue_on_error:
                            raise

        finally:
            if had_active_split:
                shutil.copy2(backup_split, active_split)
                print(f"\nRestored original active split: {active_split}")
            else:
                active_split.unlink(missing_ok=True)
                print(f"\nRemoved temporary active split: {active_split}")

        print("\nHoldout experiment complete.")
        print(f"Tagged splits are stored in: {split_dir}")
        print(f"Successful/attempted runs: {attempted - len(failures)}/{attempted}")

        if failures:
            print("Failures:")
            for tag, model_name, reason in failures:
                print(f"  {tag}, model={model_name}: {reason}")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
