"""
Plot standard seed-0 training and validation accuracy curves for the tactile classifiers.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MODEL_ORDER = ("SNN", "tSNN", "FS-SNN", "FS-tSNN", "ANN")

# Standard trainer outputs are untagged. Modify this otherwise.
STANDARD_ACCURACY_RE = re.compile(
    r"^Accuracy_(?P<run_id>\d{8}_\d{6})\.npz$"
)

FIGURE_SIZE = (5.2, 3.2)
GLOBAL_LABEL_FONT_SIZE = 9
TICK_LABEL_SIZE = 7.5
LEGEND_FONT_SIZE = 7
TITLE_FONT_SIZE = 9.5

TRAIN_LINEWIDTH = 1.05
VAL_LINEWIDTH = 1.65
TRAIN_ALPHA = 0.55
VAL_ALPHA = 0.98
MARKER_SIZE = 3.0
MARK_EVERY = 5

GRID_LINEWIDTH = 0.55
GRID_ALPHA = 0.28

SAVE_DPI = 300
SAVE_BBOX = "tight"
SAVE_PAD_INCHES = 0.03

MODEL_MARKERS = {
    "SNN": "o",
    "tSNN": "s",
    "FS-SNN": "^",
    "FS-tSNN": "D",
    "ANN": "X",
}


@dataclass(frozen=True)
class AccuracySeries:
    model: str
    path: Path
    run_id: str
    epochs: np.ndarray
    train: np.ndarray
    val: np.ndarray


def find_project_root(anchor: Path) -> Path:
    """Return the repository root containing analysis/classifiers."""
    anchor = anchor.resolve()
    start = anchor.parent if anchor.is_file() else anchor

    for candidate in [start, *start.parents]:
        if (candidate / "analysis" / "classifiers").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate the repository root containing analysis/classifiers. "
        "Place this script at analysis/scripts/learning_curves.py or run it "
        "from inside the repository."
    )


def accuracy_dir(root: Path, model: str) -> Path:
    return root / "analysis" / "classifiers" / model / "Performance" / "Accuracy"


def standard_accuracy_files(root: Path, model: str) -> list[tuple[datetime, str, Path]]:
    """Return standard, untagged accuracy files sorted from oldest to newest."""
    folder = accuracy_dir(root, model)
    if not folder.is_dir():
        return []

    found: list[tuple[datetime, str, Path]] = []
    for path in folder.glob("Accuracy_*.npz"):
        match = STANDARD_ACCURACY_RE.fullmatch(path.name)
        if match is None:
            continue

        run_id = match.group("run_id")
        try:
            stamp = datetime.strptime(run_id, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        found.append((stamp, run_id, path))

    found.sort(key=lambda item: item[0])
    return found


def parse_run_overrides(values: Iterable[str]) -> dict[str, str]:
    """Parse repeated MODEL=YYYYMMDD_HHMMSS arguments."""
    overrides: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid --run-id value {value!r}; expected MODEL=YYYYMMDD_HHMMSS."
            )
        model, run_id = value.split("=", 1)
        model = model.strip()
        run_id = run_id.strip()

        if model not in MODEL_ORDER:
            raise ValueError(
                f"Unknown model {model!r} in --run-id. Choices: {', '.join(MODEL_ORDER)}"
            )
        if re.fullmatch(r"\d{8}_\d{6}", run_id) is None:
            raise ValueError(
                f"Invalid run ID {run_id!r}; expected YYYYMMDD_HHMMSS."
            )
        overrides[model] = run_id

    return overrides


def choose_accuracy_file(
    root: Path,
    model: str,
    run_override: str | None,
) -> Path | None:
    candidates = standard_accuracy_files(root, model)
    if not candidates:
        return None

    if run_override is None:
        return candidates[-1][2]

    expected = accuracy_dir(root, model) / f"Accuracy_{run_override}.npz"
    if not expected.is_file():
        available = ", ".join(run_id for _, run_id, _ in candidates)
        raise FileNotFoundError(
            f"Requested standard run for {model} was not found: {expected}\n"
            f"Available standard runs: {available or '[none]'}"
        )
    return expected


def _first_existing_key(data: np.lib.npyio.NpzFile, names: tuple[str, ...]) -> str:
    for name in names:
        if name in data:
            return name
    raise KeyError(
        f"None of the expected keys {names} were found. Available keys: {data.files}"
    )


def load_accuracy_series(model: str, path: Path) -> AccuracySeries:
    """Load one trainer-produced accuracy file and validate its contents."""
    with np.load(path, allow_pickle=True) as data:
        epoch_key = _first_existing_key(data, ("epochs", "epoch"))
        train_key = _first_existing_key(
            data, ("train", "train_acc", "training_accuracy")
        )
        val_key = _first_existing_key(
            data, ("val", "val_acc", "validation_accuracy")
        )

        epochs = np.asarray(data[epoch_key], dtype=float).reshape(-1)
        train = np.asarray(data[train_key], dtype=float).reshape(-1)
        val = np.asarray(data[val_key], dtype=float).reshape(-1)

        match = STANDARD_ACCURACY_RE.fullmatch(path.name)
        filename_run_id = match.group("run_id") if match else path.stem
        if "run_id" in data:
            stored = np.asarray(data["run_id"]).reshape(-1)
            run_id = str(stored[0]) if len(stored) else filename_run_id
        else:
            run_id = filename_run_id

    n = min(len(epochs), len(train), len(val))
    if n == 0:
        raise ValueError(f"No learning-curve samples found in {path}")

    epochs = epochs[:n]
    train = train[:n]
    val = val[:n]

    valid = np.isfinite(epochs) & np.isfinite(train) & np.isfinite(val)
    epochs = epochs[valid]
    train = train[valid]
    val = val[valid]

    if len(epochs) == 0:
        raise ValueError(f"No finite learning-curve samples found in {path}")

    return AccuracySeries(
        model=model,
        path=path,
        run_id=run_id,
        epochs=epochs,
        train=train,
        val=val,
    )


def load_requested_series(
    root: Path,
    models: Iterable[str],
    run_overrides: dict[str, str],
) -> dict[str, AccuracySeries]:
    series: dict[str, AccuracySeries] = {}

    for model in models:
        path = choose_accuracy_file(root, model, run_overrides.get(model))
        if path is None:
            print(f"  {model:7s} -> [no standard accuracy file found; skipped]")
            continue

        loaded = load_accuracy_series(model, path)
        series[model] = loaded
        print(f"  {model:7s} -> {path} (run_id={loaded.run_id})")

    return series


def default_title(series: dict[str, AccuracySeries]) -> str:
    if "ANN" in series:
        return "Model Learning Curves"
    return "Spiking Model Learning Curves"


def choose_y_limits(
    series: dict[str, AccuracySeries],
    requested_min: float | None,
    requested_max: float | None,
) -> tuple[float, float]:
    """Choose a conventional linear y-axis that contains all plotted values."""
    values = np.concatenate(
        [np.concatenate((item.train, item.val)) for item in series.values()]
    )

    data_min = float(np.nanmin(values))
    data_max = float(np.nanmax(values))

    if requested_min is None:
        y_min = max(0.0, 5.0 * np.floor((data_min - 2.0) / 5.0))
    else:
        y_min = requested_min

    if requested_max is None:
        y_max = min(100.5, max(100.0, 5.0 * np.ceil((data_max + 1.0) / 5.0)))
    else:
        y_max = requested_max

    if y_min >= y_max:
        raise ValueError(f"Invalid y-axis limits: {y_min} >= {y_max}")

    return y_min, y_max


def plot_learning_curves(
    series: dict[str, AccuracySeries],
    output_path: Path,
    *,
    title: str,
    show: bool,
    y_min: float | None,
    y_max: float | None,
) -> None:
    if not series:
        raise RuntimeError("No standard classifier accuracy metrics were found.")

    ordered_models = [model for model in MODEL_ORDER if model in series]
    cycle_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not cycle_colors:
        cycle_colors = [None] * len(ordered_models)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    model_handles: list[Line2D] = []

    for index, model in enumerate(ordered_models):
        item = series[model]
        color = cycle_colors[index % len(cycle_colors)] if cycle_colors else None
        marker = MODEL_MARKERS.get(model, "o")

        ax.plot(
            item.epochs,
            item.train,
            linestyle="--",
            linewidth=TRAIN_LINEWIDTH,
            alpha=TRAIN_ALPHA,
            color=color,
            zorder=1,
        )

        ax.plot(
            item.epochs,
            item.val,
            linestyle="-",
            linewidth=VAL_LINEWIDTH,
            alpha=VAL_ALPHA,
            color=color,
            marker=marker,
            markersize=MARKER_SIZE,
            markevery=MARK_EVERY,
            markeredgewidth=0.6,
            zorder=2,
        )

        model_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linestyle="-",
                linewidth=VAL_LINEWIDTH,
                marker=marker,
                markersize=MARKER_SIZE + 0.5,
                label=model,
            )
        )

    style_handles = [
        Line2D(
            [0],
            [0],
            linestyle="--",
            linewidth=TRAIN_LINEWIDTH,
            alpha=TRAIN_ALPHA,
            label="Training",
        ),
        Line2D(
            [0],
            [0],
            linestyle="-",
            linewidth=VAL_LINEWIDTH,
            alpha=VAL_ALPHA,
            label="Validation",
        ),
    ]

    max_epoch = max(float(np.max(item.epochs)) for item in series.values())
    x_max = max(1.0, max_epoch)
    tick_step = 5 if x_max <= 60 else 10

    ax.set_xlim(1, x_max)
    ax.set_xticks(np.arange(tick_step, x_max + 0.1, tick_step))

    lower, upper = choose_y_limits(series, y_min, y_max)
    ax.set_ylim(lower, upper)

    ax.set_xlabel("Epoch", fontsize=GLOBAL_LABEL_FONT_SIZE)
    ax.set_ylabel("Accuracy (%)", fontsize=GLOBAL_LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)

    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.grid(axis="y", linewidth=GRID_LINEWIDTH, alpha=GRID_ALPHA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    model_legend = ax.legend(
        handles=model_handles,
        loc="lower right",
        ncol=2 if len(model_handles) >= 4 else 1,
        frameon=True,
        fontsize=LEGEND_FONT_SIZE,
        title="Model",
        title_fontsize=LEGEND_FONT_SIZE,
        handlelength=2.2,
        columnspacing=1.0,
    )
    ax.add_artist(model_legend)

    ax.legend(
        handles=style_handles,
        loc="lower left",
        frameon=True,
        fontsize=LEGEND_FONT_SIZE,
        title="Curve",
        title_fontsize=LEGEND_FONT_SIZE,
        handlelength=2.2,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches=SAVE_BBOX,
        pad_inches=SAVE_PAD_INCHES,
    )

    if show:
        plt.show()
    plt.close(fig)

    print(f"Saved: {output_path}")


def list_runs(root: Path, models: Iterable[str]) -> None:
    print("Standard, untagged learning-curve metric files:")
    for model in models:
        candidates = standard_accuracy_files(root, model)
        print(f"\n{model}:")
        if not candidates:
            print("  [none]")
            continue
        for _, run_id, path in candidates:
            print(f"  {run_id}  {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot standard training/validation accuracy curves from classifier "
            "Performance/Accuracy metric files. No training or inference is run."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
        help=(
            "Models to plot. Default: all five; missing ANN metrics are skipped "
            "automatically."
        ),
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=[],
        metavar="MODEL=YYYYMMDD_HHMMSS",
        help=(
            "Pin a specific standard run for one model. May be supplied more "
            "than once. Otherwise the newest untagged standard run is used."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output PDF path. Default: "
            "analysis/scripts/learning_curves/learning_curves.pdf"
        ),
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help=(
            "Optional figure title. Default is 'Model Learning Curves' when ANN "
            "is present, otherwise 'Spiking Model Learning Curves'."
        ),
    )
    parser.add_argument(
        "--y-min",
        type=float,
        default=None,
        help="Optional fixed lower y-axis limit (percent accuracy).",
    )
    parser.add_argument(
        "--y-max",
        type=float,
        default=None,
        help="Optional fixed upper y-axis limit (percent accuracy).",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List available untagged standard metric files and exit.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving it.",
    )
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    root = find_project_root(script_path)

    requested_models = list(dict.fromkeys(args.models))

    if args.list_runs:
        list_runs(root, requested_models)
        return

    try:
        run_overrides = parse_run_overrides(args.run_id)
    except ValueError as exc:
        parser.error(str(exc))

    print("Using standard accuracy metrics:")
    series = load_requested_series(root, requested_models, run_overrides)

    if not series:
        raise RuntimeError(
            "No standard Accuracy_YYYYMMDD_HHMMSS.npz files were found in the "
            "requested classifier folders."
        )

    if args.output is None:
        output_path = (
            root
            / "analysis"
            / "scripts"
            / "learning_curves"
            / "learning_curves.pdf"
        )
    else:
        output_path = Path(args.output).expanduser().resolve()
        if output_path.suffix.lower() != ".pdf":
            output_path = output_path.with_suffix(".pdf")

    title = args.title if args.title is not None else default_title(series)

    plot_learning_curves(
        series,
        output_path,
        title=title,
        show=args.show,
        y_min=args.y_min,
        y_max=args.y_max,
    )


if __name__ == "__main__":
    main()
