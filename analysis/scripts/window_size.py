"""
Run rate-coded classifier ablations over window size and overlap.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


DEFAULT_WINDOW_SIZES = [50, 100, 150, 200]
DEFAULT_OVERLAPS = [0, 20, 40, 60]
DEFAULT_MODELS = ["SNN", "FS-SNN", "ANN"]

MODEL_RELATIVE_PATHS = {
    "SNN": Path("analysis/classifiers/SNN/SNN.py"),
    "FS-SNN": Path("analysis/classifiers/FS-SNN/FS-SNN.py"),
    "ANN": Path("analysis/classifiers/ANN/ANN.py"),
}


class PatchError(RuntimeError):
    """Raised when a trainer does not match the expected project structure."""


def find_project_root(anchor: Path) -> Path:
    """Find the repository root containing both analysis/ and data/."""

    anchor = anchor.resolve()
    search_from = anchor.parent if anchor.is_file() else anchor

    for candidate in [search_from, *search_from.parents]:
        if (candidate / "analysis").is_dir() and (candidate / "data").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate the project root. Place this script at "
        "analysis/scripts/window_size.py inside the NTP repository."
    )


def stride_for_overlap(window_size: int, overlap_percent: int) -> int:
    """Return integer stride for a window size and percent overlap."""

    if window_size <= 0:
        raise ValueError(f"Window size must be positive, got {window_size}.")
    if not 0 <= overlap_percent < 100:
        raise ValueError(
            f"Overlap must be in [0, 100), got {overlap_percent}%."
        )

    exact_stride = window_size * (1.0 - overlap_percent / 100.0)
    stride = int(round(exact_stride))

    if stride <= 0:
        raise ValueError(
            f"Window {window_size} with {overlap_percent}% overlap produced "
            f"an invalid stride ({stride})."
        )

    return stride


def _replace_exactly_once(
    source: str,
    pattern: str,
    replacement: str,
    description: str,
) -> str:
    """Regex-replace exactly one occurrence, otherwise fail loudly."""

    updated, count = re.subn(pattern, replacement, source, flags=re.MULTILINE)
    if count != 1:
        raise PatchError(
            f"Expected exactly one {description} in trainer source, found {count}."
        )
    return updated


def patched_trainer_source(
    source: str,
    *,
    model_name: str,
    window_size: int,
    overlap_percent: int,
) -> str:
    """Return trainer source configured for one window/overlap combination."""

    stride = stride_for_overlap(window_size, overlap_percent)
    tag = f"_W{window_size}_O{overlap_percent}"

    source = _replace_exactly_once(
        source,
        r"^([ \t]*)WINDOW_SIZE\s*=\s*\d+\s*(?:#.*)?$",
        rf"\g<1>WINDOW_SIZE = {window_size}",
        "WINDOW_SIZE assignment",
    )
    source = _replace_exactly_once(
        source,
        r"^([ \t]*)STRIDE\s*=\s*\d+\s*(?:#.*)?$",
        rf"\g<1>STRIDE = {stride}",
        "STRIDE assignment",
    )

    # Preserves the original relationship between the physical window duration and
    # the number of SNN simulation steps.
    if model_name in {"SNN", "FS-SNN"}:
        source = _replace_exactly_once(
            source,
            r"^([ \t]*)NUM_STEPS\s*=\s*\d+\s*(?:#.*)?$",
            rf"\g<1>NUM_STEPS = {window_size}",
            "NUM_STEPS assignment",
        )

    run_id_pattern = (
        r'''^([ \t]*)run_id\s*=\s*datetime\.datetime\.now\(\)\.strftime\('''
        r'''["']%Y%m%d_%H%M%S["']\)\s*$'''
    )
    run_id_replacement = (
        rf'''\g<1>run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "{tag}"'''
    )
    source = _replace_exactly_once(
        source,
        run_id_pattern,
        run_id_replacement,
        "run_id timestamp assignment",
    )

    source = re.sub(
        r"\(\d+% overlap\)",
        f"({overlap_percent}% overlap)",
        source,
    )

    return source


def validate_trainer(
    trainer_path: Path,
    *,
    model_name: str,
    window_size: int,
    overlap_percent: int,
) -> None:
    """Confirm the trainer exists and can be safely patched."""

    if not trainer_path.is_file():
        raise FileNotFoundError(f"Trainer not found: {trainer_path}")

    source = trainer_path.read_text(encoding="utf-8")
    patched = patched_trainer_source(
        source,
        model_name=model_name,
        window_size=window_size,
        overlap_percent=overlap_percent,
    )

    # Compile the generated source without executing training.
    compile(patched, str(trainer_path), "exec")


def run_configuration(
    *,
    project_root: Path,
    model_name: str,
    window_size: int,
    overlap_percent: int,
    dry_run: bool,
) -> None:
    """Validate or execute one model/window/overlap training run."""

    trainer_path = project_root / MODEL_RELATIVE_PATHS[model_name]
    stride = stride_for_overlap(window_size, overlap_percent)
    tag = f"_W{window_size}_O{overlap_percent}"

    if not trainer_path.is_file():
        raise FileNotFoundError(
            f"Missing trainer for {model_name}: {trainer_path}\n"
            "If this is ANN, make sure analysis/classifiers/ANN/ANN.py from the "
            "ANN baseline step has been added to the repository."
        )

    source = trainer_path.read_text(encoding="utf-8")
    patched = patched_trainer_source(
        source,
        model_name=model_name,
        window_size=window_size,
        overlap_percent=overlap_percent,
    )
    compile(patched, str(trainer_path), "exec")

    step_text = f" | steps={window_size}" if model_name in {"SNN", "FS-SNN"} else ""
    print(
        f"[{model_name}] window={window_size} ms | overlap={overlap_percent}% "
        f"| stride={stride} ms{step_text} | tag={tag}"
    )

    if dry_run:
        return

    # The temporary copy must live beside the real trainer. Existing trainers
    # derive output paths and the project root from __file__, so this preserves
    # all standard storage behavior without changing the original source.
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".py",
            prefix=f"._window_size_{model_name.replace('-', '_')}_",
            dir=trainer_path.parent,
            delete=False,
        ) as temp_file:
            temp_file.write(patched)
            temp_path = Path(temp_file.name)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        subprocess.run(
            [sys.executable, str(temp_path)],
            cwd=project_root,
            env=env,
            check=True,
        )
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(
                    f"Warning: could not delete temporary trainer {temp_path}: {exc}",
                    file=sys.stderr,
                )


def unique_preserving_order(values: Iterable[int]) -> list[int]:
    """Remove duplicate integer values while preserving command-line order."""

    return list(dict.fromkeys(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train SNN, FS-SNN, and ANN over combinations of rate-window size "
            "and overlap, tagging all normal outputs with _W<size>_O<overlap>."
        )
    )
    parser.add_argument(
        "--window-sizes",
        nargs="+",
        type=int,
        default=DEFAULT_WINDOW_SIZES,
        help="Window sizes in ms (default: 50 100 150 200).",
    )
    parser.add_argument(
        "--overlaps",
        nargs="+",
        type=int,
        default=DEFAULT_OVERLAPS,
        help="Overlap percentages (default: 0 20 40 60).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_RELATIVE_PATHS),
        default=DEFAULT_MODELS,
        help="Models to run (default: SNN FS-SNN ANN).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all requested configurations without training.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later runs if one configuration fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = find_project_root(Path(__file__))
    window_sizes = unique_preserving_order(args.window_sizes)
    overlaps = unique_preserving_order(args.overlaps)
    models = list(dict.fromkeys(args.models))

    # Validate parameter values before starting any expensive training.
    combinations: list[tuple[int, int, int]] = []
    for window_size in window_sizes:
        for overlap_percent in overlaps:
            stride = stride_for_overlap(window_size, overlap_percent)
            combinations.append((window_size, overlap_percent, stride))

    total_runs = len(models) * len(combinations)

    print(f"Project root: {project_root}")
    print(f"Models: {', '.join(models)}")
    print(f"Window sizes (ms): {window_sizes}")
    print(f"Overlaps (%): {overlaps}")
    print(f"Window/overlap combinations: {len(combinations)}")
    print(f"Total model training runs: {total_runs}")
    print("Using each trainer's existing split, seed, width, optimizer, and epochs.")
    print("For SNN and FS-SNN, NUM_STEPS is set equal to WINDOW_SIZE for each run.")
    if args.dry_run:
        print("DRY RUN: trainers will be patched/compiled but not executed.")
    print()

    failures: list[str] = []
    run_number = 0

    # Group by window/overlap so all architectures are compared under the same
    # setting before moving to the next configuration.
    for window_size, overlap_percent, _stride in combinations:
        for model_name in models:
            run_number += 1
            print("=" * 78)
            print(f"Run {run_number}/{total_runs}")

            try:
                run_configuration(
                    project_root=project_root,
                    model_name=model_name,
                    window_size=window_size,
                    overlap_percent=overlap_percent,
                    dry_run=args.dry_run,
                )
            except (OSError, PatchError, subprocess.CalledProcessError, ValueError) as exc:
                description = (
                    f"{model_name} W{window_size} O{overlap_percent}: {exc}"
                )
                failures.append(description)
                print(f"ERROR: {description}", file=sys.stderr)

                if not args.continue_on_error:
                    raise SystemExit(1) from exc

    print("=" * 78)
    if failures:
        print(f"Completed with {len(failures)} failed run(s):", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)

    if args.dry_run:
        print(f"Dry run successful: validated {total_runs} configurations.")
    else:
        print(f"Completed all {total_runs} training runs successfully.")


if __name__ == "__main__":
    main()
