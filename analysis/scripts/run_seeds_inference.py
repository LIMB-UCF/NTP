"""
Evaluate standard and repeated-seed classifier checkpoints on their matching test splits.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import importlib.util
import math
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# NumPy compatability fix for accessing certain seeded splits.
def install_numpy_pickle_compatibility() -> None:
    """Allow NumPy 1.x to read object arrays pickled by NumPy 2.x."""

    try:
        importlib.import_module("numpy._core.multiarray")
        return
    except ModuleNotFoundError:
        pass

    np_core = importlib.import_module("numpy.core")
    np_multiarray = importlib.import_module("numpy.core.multiarray")

    sys.modules.setdefault("numpy._core", np_core)
    sys.modules.setdefault("numpy._core.multiarray", np_multiarray)


DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_MODELS = ["SNN", "tSNN", "FS-SNN", "FS-tSNN", "ANN"]
WIDTH = 1000
DEFAULT_BATCH_SIZE = 128

INPUT_SIZE = 9
NUM_CLASSES = 21
BETA = 0.95
WINDOW_SIZE = 150
STRIDE = 90
NUM_STEPS = 150

RATE_MODELS = {"SNN", "FS-SNN", "ANN"}
TEMPORAL_MODELS = {"tSNN", "FS-tSNN"}
FS_MODELS = {"FS-SNN", "FS-tSNN"}

CLASS_TO_TYPE = np.asarray(
    [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4],
    dtype=np.int64,
)

TAGGED_WEIGHTS_RE = re.compile(
    r"^Weights_(?P<date>\d{8})_(?P<time>\d{6})_H(?P<width>\d+)\.pt$"
)
STANDARD_WEIGHTS_RE = re.compile(
    r"^Weights_(?P<date>\d{8})_(?P<time>\d{6})\.pt$"
)
SEED_WEIGHTS_RE = re.compile(
    r"^Weights_(?P<date>\d{8})_(?P<time>\d{6})_S(?P<seed>\d+)\.pt$"
)


def find_project_root(anchor: Path) -> Path:
    """Return the repository root containing analysis and data."""

    anchor = anchor.resolve()
    start = anchor.parent if anchor.is_file() else anchor

    for candidate in [start, *start.parents]:
        if (candidate / "analysis").is_dir() and (candidate / "data").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate the project root containing analysis/ and data/."
    )


def classifier_paths(root: Path) -> dict[str, Path]:
    """Return the classifier training-file path for each model."""

    base = root / "analysis" / "classifiers"
    return {
        "SNN": base / "SNN" / "SNN.py",
        "tSNN": base / "tSNN" / "tSNN.py",
        "FS-SNN": base / "FS-SNN" / "FS-SNN.py",
        "FS-tSNN": base / "FS-tSNN" / "FS-tSNN.py",
        "ANN": base / "ANN" / "ANN.py",
    }


def checkpoint_timestamp(match: re.Match[str]) -> datetime.datetime:
    """Return the datetime encoded in a checkpoint filename match."""

    return datetime.datetime.strptime(
        f"{match.group('date')}_{match.group('time')}",
        "%Y%m%d_%H%M%S",
    )


def find_latest_checkpoint(model_dir: Path, width: int) -> Path:
    """Return the newest checkpoint for one model and hidden width."""

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    candidates: list[tuple[datetime.datetime, Path]] = []

    for path in model_dir.iterdir():
        if not path.is_file():
            continue

        if width == 1000:
            match = STANDARD_WEIGHTS_RE.match(path.name)
            if match is not None:
                candidates.append((checkpoint_timestamp(match), path))
            continue

        match = TAGGED_WEIGHTS_RE.match(path.name)
        if match is None:
            continue

        if int(match.group("width")) != width:
            continue

        candidates.append((checkpoint_timestamp(match), path))

    if not candidates:
        if width == 1000:
            expected = "an untagged Weights_YYYYMMDD_HHMMSS.pt checkpoint"
        else:
            expected = f"a Weights_YYYYMMDD_HHMMSS_H{width}.pt checkpoint"

        raise FileNotFoundError(
            f"Could not find {expected} in {model_dir}."
        )

    return max(candidates, key=lambda item: item[0])[1]


def load_module_from_path(path: Path, model_name: str):
    """Load a classifier source file as a Python module."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Classifier source not found for {model_name}: {path}"
        )

    module_name = f"_hidden_size_inference_{model_name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load classifier module from {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_model(model_name: str, source_path: Path, width: int) -> nn.Module:
    """Construct one classifier with the requested hidden width."""

    module = load_module_from_path(source_path, model_name)

    if model_name in {"SNN", "FS-SNN"}:
        model = module.RateCodedSNN(
            INPUT_SIZE,
            width,
            width,
            NUM_CLASSES,
            BETA,
            NUM_STEPS,
        )
    elif model_name in {"tSNN", "FS-tSNN"}:
        model = module.TemporalSNN(
            INPUT_SIZE,
            width,
            width,
            NUM_CLASSES,
            BETA,
        )
    elif model_name == "ANN":
        model = module.ANN(
            INPUT_SIZE,
            width,
            width,
            NUM_CLASSES,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def checkpoint_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Return a model state dictionary from a checkpoint."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Unsupported checkpoint type in {checkpoint_path}: {type(checkpoint)!r}"
        )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }


def load_checkpoint_model(
    model_name: str,
    source_path: Path,
    checkpoint_path: Path,
    width: int,
) -> nn.Module:
    """Construct a model and load one hidden-size checkpoint."""

    model = build_model(model_name, source_path, width)
    state_dict = checkpoint_state_dict(checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    return model


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable model parameters."""

    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def split_seed(split_path: Path) -> Optional[int]:
    """Return the seed stored in a split file when available."""

    with np.load(split_path, allow_pickle=True) as data:
        if "seed" not in data:
            return None

        values = np.asarray(data["seed"]).reshape(-1)
        return int(values[0]) if len(values) else None


def first_spike_cutoff(spikes_tc: np.ndarray) -> Optional[int]:
    """Return the strict first-spike cutoff for a spike train."""

    first_times: list[int] = []

    for channel in range(spikes_tc.shape[1]):
        indices = np.flatnonzero(spikes_tc[:, channel])

        if indices.size == 0:
            return None

        first_times.append(int(indices[0]))

    return min(max(first_times) + 1, spikes_tc.shape[0])


def rate_windows(
    spikes_tc: np.ndarray,
    *,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> np.ndarray:
    """Return rate-coded windows with shape windows by channels."""

    spikes_ct = spikes_tc[:, :INPUT_SIZE].T
    channels, time_steps = spikes_ct.shape
    windows: list[np.ndarray] = []

    start = 0

    while start < time_steps:
        end = min(start + window_size, time_steps)
        segment = spikes_ct[:, start:end]
        windows.append(segment.mean(axis=1).astype(np.float32))

        if end >= time_steps:
            break

        start += stride

    if not windows:
        return np.zeros((1, channels), dtype=np.float32)

    return np.stack(windows, axis=0)


def prepare_sample(
    spikes_tc: np.ndarray,
    model_name: str,
) -> Optional[np.ndarray]:
    """Apply first-spike truncation when required."""

    if model_name not in FS_MODELS:
        return spikes_tc

    cutoff = first_spike_cutoff(spikes_tc)

    if cutoff is None:
        return None

    return spikes_tc[:cutoff]


def pad_temporal_batch(
    spikes_list: list[np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length temporal spike trains for one batch."""

    lengths = np.asarray([spikes.shape[0] for spikes in spikes_list], dtype=np.int64)
    max_length = int(lengths.max())

    batch = np.zeros(
        (len(spikes_list), INPUT_SIZE, max_length),
        dtype=np.float32,
    )

    for index, spikes in enumerate(spikes_list):
        batch[index, :, :spikes.shape[0]] = spikes[:, :INPUT_SIZE].T

    return torch.from_numpy(batch), torch.from_numpy(lengths)


@torch.inference_mode()
def predict_batch(
    model: nn.Module,
    model_name: str,
    spikes_batch: list[np.ndarray],
    *,
    device: torch.device,
) -> list[Optional[np.ndarray]]:
    """Return class-score vectors aligned to one raw spike batch."""

    prepared: list[tuple[int, np.ndarray]] = []
    outputs: list[Optional[np.ndarray]] = [None] * len(spikes_batch)

    for position, spikes in enumerate(spikes_batch):
        sample = prepare_sample(spikes, model_name)

        if sample is not None:
            prepared.append((position, sample))

    if not prepared:
        return outputs

    if model_name in RATE_MODELS:
        all_windows: list[np.ndarray] = []
        counts: list[int] = []
        positions: list[int] = []

        for position, sample in prepared:
            windows = rate_windows(sample)

            all_windows.append(windows)
            counts.append(int(windows.shape[0]))
            positions.append(position)

        x = torch.from_numpy(
            np.concatenate(all_windows, axis=0)
        ).to(device, non_blocking=True)

        window_scores = model(x).detach().cpu().numpy()

        offset = 0
        for position, count in zip(positions, counts):
            outputs[position] = window_scores[offset:offset + count].mean(axis=0)
            offset += count

        return outputs

    temporal = [sample for _, sample in prepared]
    x, lengths = pad_temporal_batch(temporal)

    x = x.to(device, non_blocking=True)
    lengths = lengths.to(device, non_blocking=True)

    batch_scores = model(x, lengths).detach().cpu().numpy()

    for local_index, (position, _) in enumerate(prepared):
        outputs[position] = batch_scores[local_index]

    return outputs


def synchronize(device: torch.device) -> None:
    """Synchronize accelerator work when required."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _accumulate_layer_spike_stats(
    layer_spikes: torch.Tensor,
    timestep: int,
    last_spike: torch.Tensor,
    valid_samples: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return spike count, ISI sum, and ISI count for one layer timestep."""

    active = layer_spikes > 0

    if valid_samples is not None:
        active = active & valid_samples.unsqueeze(1)

    previous = last_spike[active]
    has_previous = previous >= 0

    isi_sum = (timestep - previous[has_previous]).sum()
    isi_count = has_previous.sum()
    spike_count = active.sum()

    last_spike[active] = timestep

    return spike_count, isi_sum, isi_count


@torch.inference_mode()
def rate_batch_spike_stats(
    model: nn.Module,
    x: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    """Return pooled spike and ISI statistics for one rate-coded batch."""

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    mem3 = model.lif3.init_leaky()

    batch_size = int(x.shape[0])
    hidden1 = int(model.fc1.out_features)
    hidden2 = int(model.fc2.out_features)
    output_size = int(model.fc3.out_features)
    num_steps = int(model.num_steps)

    last1 = torch.full(
        (batch_size, hidden1),
        -1,
        dtype=torch.long,
        device=x.device,
    )
    last2 = torch.full(
        (batch_size, hidden2),
        -1,
        dtype=torch.long,
        device=x.device,
    )
    last3 = torch.full(
        (batch_size, output_size),
        -1,
        dtype=torch.long,
        device=x.device,
    )

    total_spikes = torch.zeros((), dtype=torch.long, device=x.device)
    total_synops = torch.zeros((), dtype=torch.long, device=x.device)
    isi_sum = torch.zeros((), dtype=torch.long, device=x.device)
    isi_count = torch.zeros((), dtype=torch.long, device=x.device)

    for timestep in range(num_steps):
        cur1 = model.fc1(x)
        spk1, mem1 = model.lif1(cur1, mem1)

        cur2 = model.fc2(spk1)
        spk2, mem2 = model.lif2(cur2, mem2)

        cur3 = model.fc3(spk2)
        spk3, mem3 = model.lif3(cur3, mem3)

        total_synops += (
            (spk1 > 0).sum() * hidden2
            + (spk2 > 0).sum() * output_size
        )

        for layer_spikes, last_spike in (
            (spk1, last1),
            (spk2, last2),
            (spk3, last3),
        ):
            layer_count, layer_isi_sum, layer_isi_count = (
                _accumulate_layer_spike_stats(
                    layer_spikes,
                    timestep,
                    last_spike,
                )
            )
            total_spikes += layer_count
            isi_sum += layer_isi_sum
            isi_count += layer_isi_count

    possible_events = (
        batch_size
        * num_steps
        * (hidden1 + hidden2 + output_size)
    )

    return (
        int(total_spikes.item()),
        int(possible_events),
        int(isi_sum.item()),
        int(isi_count.item()),
        int(total_synops.item()),
    )


@torch.inference_mode()
def temporal_batch_spike_stats(
    model: nn.Module,
    x: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    """Return pooled spike and ISI statistics for one temporal batch."""

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    mem3 = model.lif3.init_leaky()

    batch_size = int(x.shape[0])
    hidden1 = int(model.fc1.out_features)
    hidden2 = int(model.fc2.out_features)
    output_size = int(model.fc3.out_features)
    num_steps = int(x.shape[2])

    last1 = torch.full(
        (batch_size, hidden1),
        -1,
        dtype=torch.long,
        device=x.device,
    )
    last2 = torch.full(
        (batch_size, hidden2),
        -1,
        dtype=torch.long,
        device=x.device,
    )
    last3 = torch.full(
        (batch_size, output_size),
        -1,
        dtype=torch.long,
        device=x.device,
    )

    total_spikes = torch.zeros((), dtype=torch.long, device=x.device)
    total_synops = torch.zeros((), dtype=torch.long, device=x.device)
    isi_sum = torch.zeros((), dtype=torch.long, device=x.device)
    isi_count = torch.zeros((), dtype=torch.long, device=x.device)

    for timestep in range(num_steps):
        spk_in = x[:, :, timestep]

        cur1 = model.fc1(spk_in)
        spk1, mem1 = model.lif1(cur1, mem1)

        cur2 = model.fc2(spk1)
        spk2, mem2 = model.lif2(cur2, mem2)

        cur3 = model.fc3(spk2)
        spk3, mem3 = model.lif3(cur3, mem3)

        valid_samples = timestep < lengths

        total_synops += (
            ((spk1 > 0) & valid_samples.unsqueeze(1)).sum() * hidden2
            + ((spk2 > 0) & valid_samples.unsqueeze(1)).sum() * output_size
        )

        for layer_spikes, last_spike in (
            (spk1, last1),
            (spk2, last2),
            (spk3, last3),
        ):
            layer_count, layer_isi_sum, layer_isi_count = (
                _accumulate_layer_spike_stats(
                    layer_spikes,
                    timestep,
                    last_spike,
                    valid_samples,
                )
            )
            total_spikes += layer_count
            isi_sum += layer_isi_sum
            isi_count += layer_isi_count

    possible_events = int(
        lengths.sum().item()
        * (hidden1 + hidden2 + output_size)
    )

    return (
        int(total_spikes.item()),
        possible_events,
        int(isi_sum.item()),
        int(isi_count.item()),
        int(total_synops.item()),
    )


def spike_activity_metrics(
    model: nn.Module,
    model_name: str,
    spikes: list[np.ndarray],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Return classifier-wide spike density, mean ISI, MSPS, and SynOps per sample."""

    if model_name == "ANN":
        return float("nan"), float("nan"), float("nan"), float("nan")

    model.eval()
    model.to(device)

    total_spikes = 0
    total_possible_events = 0
    total_isi_sum = 0
    total_isi_count = 0
    total_synops = 0
    total_evaluated_samples = 0

    for start in range(0, len(spikes), batch_size):
        end = min(start + batch_size, len(spikes))
        raw_batch = spikes[start:end]

        prepared = [
            sample
            for sample in (
                prepare_sample(spikes_tc, model_name)
                for spikes_tc in raw_batch
            )
            if sample is not None
        ]

        if not prepared:
            continue

        total_evaluated_samples += len(prepared)

        if model_name in {"SNN", "FS-SNN"}:
            windows = [
                rate_windows(sample)
                for sample in prepared
            ]
            x = torch.from_numpy(
                np.concatenate(windows, axis=0)
            ).to(device, non_blocking=True)

            (
                spike_count,
                possible_events,
                batch_isi_sum,
                batch_isi_count,
                batch_synops,
            ) = rate_batch_spike_stats(model, x)
        else:
            x, lengths = pad_temporal_batch(prepared)
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            (
                spike_count,
                possible_events,
                batch_isi_sum,
                batch_isi_count,
                batch_synops,
            ) = temporal_batch_spike_stats(
                model,
                x,
                lengths,
            )

        total_spikes += spike_count
        total_possible_events += possible_events
        total_isi_sum += batch_isi_sum
        total_isi_count += batch_isi_count
        total_synops += batch_synops

    spike_density = (
        total_spikes / total_possible_events
        if total_possible_events
        else float("nan")
    )
    mean_isi = (
        total_isi_sum / total_isi_count
        if total_isi_count
        else float("nan")
    )
    mean_spikes_per_sample = (
        total_spikes / total_evaluated_samples
        if total_evaluated_samples
        else float("nan")
    )
    synops_per_sample = (
        total_synops / total_evaluated_samples
        if total_evaluated_samples
        else float("nan")
    )

    return (
        float(spike_density),
        float(mean_isi),
        float(mean_spikes_per_sample),
        float(synops_per_sample),
    )


def inference(
    model: nn.Module,
    model_name: str,
    spikes: list[np.ndarray],
    labels: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run timed inference over preloaded test spike trains."""

    model.eval()
    model.to(device)

    y_true: list[int] = []
    y_pred: list[int] = []
    skipped = 0

    synchronize(device)
    start_time = time.perf_counter()

    for start in range(0, len(spikes), batch_size):
        end = min(start + batch_size, len(spikes))
        batch_outputs = predict_batch(
            model,
            model_name,
            spikes[start:end],
            device=device,
        )

        for local_index, scores in enumerate(batch_outputs):
            if scores is None:
                skipped += 1
                continue

            y_true.append(int(labels[start + local_index]))
            y_pred.append(int(np.argmax(scores)))

    synchronize(device)
    elapsed = time.perf_counter() - start_time

    return (
        np.asarray(y_true, dtype=np.int64),
        np.asarray(y_pred, dtype=np.int64),
        skipped,
        elapsed,
    )


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return exact classification accuracy."""

    if len(y_true) == 0:
        return float("nan")

    return float(np.mean(y_true == y_pred))


def type_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return texture-type classification accuracy."""

    if len(y_true) == 0:
        return float("nan")

    return float(
        np.mean(CLASS_TO_TYPE[y_true] == CLASS_TO_TYPE[y_pred])
    )


def warm_up_device(device: torch.device) -> None:
    """Initialize the selected accelerator before timed model runs."""

    if device.type != "cuda":
        return

    x = torch.ones((32, 32), device=device)
    for _ in range(3):
        x = x @ x

    synchronize(device)
    del x


def device_description(device: torch.device) -> str:
    """Return a readable description of the inference device."""

    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()

        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"

    return str(device)


def find_latest_seed_checkpoint(model_dir: Path, seed: int) -> Path:
    """Return the newest base-width checkpoint tagged with one training seed."""

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    candidates: list[tuple[datetime.datetime, Path]] = []

    for path in model_dir.iterdir():
        if not path.is_file():
            continue

        match = SEED_WEIGHTS_RE.match(path.name)
        if match is None or int(match.group("seed")) != seed:
            continue

        candidates.append((checkpoint_timestamp(match), path))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find a Weights_YYYYMMDD_HHMMSS_S{seed}.pt checkpoint in {model_dir}."
        )

    return max(candidates, key=lambda item: item[0])[1]


def split_path_for_seed(
    root: Path,
    seed: int,
    standard_split: Path | None,
    split_dir: Path | None,
) -> Path:
    """Return the standard split for seed 0 or the matching tagged split otherwise."""

    if seed == 0:
        return (
            standard_split.resolve()
            if standard_split is not None
            else root / "data" / "splits" / "split.npz"
        )

    directory = (
        split_dir.resolve()
        if split_dir is not None
        else root / "data" / "splits"
    )
    return directory / f"split_S{seed}.npz"


def format_sigfigs(value: float, sigfigs: int = 5) -> str:
    """Format a finite value using a fixed-point representation with significant digits."""

    if not np.isfinite(value):
        return "N/A"
    if value == 0:
        return "0"

    magnitude = math.floor(math.log10(abs(value)))
    decimals = max(sigfigs - magnitude - 1, 0)
    return f"{value:,.{decimals}f}"


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Return mean and sample standard deviation over finite values."""

    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return float("nan"), float("nan")
    if finite.size == 1:
        return float(finite[0]), float("nan")

    return float(np.mean(finite)), float(np.std(finite, ddof=1))


def format_mean_std(mean: float, std: float) -> str:
    """Format a mean and standard deviation using five significant digits."""

    if not np.isfinite(mean):
        return "N/A"
    if not np.isfinite(std):
        return f"{format_sigfigs(mean)} +/- N/A"
    return f"{format_sigfigs(mean)} +/- {format_sigfigs(std)}"


def print_individual_results(rows: list[dict[str, object]]) -> None:
    """Print one inference-results row for every model and seed."""

    print()
    print("Individual model/seed results")
    print(
        f"{'Seed':>4} {'Model':<8} {'Parameters':>12} "
        f"{'Acc.':>10} {'Type Acc.':>11} {'Spk. Dens.':>12} "
        f"{'Mean ISI':>12} {'MSPS':>14} {'SynOps/S':>16} {'Time (ms/S)':>14}"
    )
    print("-" * 128)

    for row in rows:
        spike_density = float(row["spike_density_pct"])
        mean_isi = float(row["mean_isi_steps"])
        msps = float(row["mean_spikes_per_sample"])
        synops = float(row["synops_per_sample"])
        time_ms = float(row["inference_time_ms_per_sample"])

        print(
            f"{int(row['seed']):>4d} "
            f"{str(row['model']):<8} "
            f"{int(row['parameter_count']):>12,d} "
            f"{format_sigfigs(float(row['accuracy_pct'])):>9}% "
            f"{format_sigfigs(float(row['type_accuracy_pct'])):>10}% "
            f"{('N/A' if np.isnan(spike_density) else format_sigfigs(spike_density) + '%'):>12} "
            f"{format_sigfigs(mean_isi):>12} "
            f"{format_sigfigs(msps):>14} "
            f"{format_sigfigs(synops):>16} "
            f"{format_sigfigs(time_ms):>14}"
        )


def summarize_rows(
    rows: list[dict[str, object]],
    models: list[str],
) -> list[dict[str, object]]:
    """Return the paper-facing mean and standard deviation for each model."""

    summary: list[dict[str, object]] = []

    for model_name in models:
        model_rows = [row for row in rows if row["model"] == model_name]
        if not model_rows:
            continue

        acc_mean, acc_std = mean_and_std(
            [float(row["accuracy_pct"]) for row in model_rows]
        )
        type_mean, type_std = mean_and_std(
            [float(row["type_accuracy_pct"]) for row in model_rows]
        )
        time_mean, time_std = mean_and_std(
            [float(row["inference_time_ms_per_sample"]) for row in model_rows]
        )
        density_mean, density_std = mean_and_std(
            [float(row["spike_density_pct"]) for row in model_rows]
        )
        synops_mean, synops_std = mean_and_std(
            [float(row["synops_per_sample"]) for row in model_rows]
        )

        summary.append(
            {
                "model": model_name,
                "n_seeds": len(model_rows),
                "accuracy_mean_pct": acc_mean,
                "accuracy_std_pct": acc_std,
                "type_accuracy_mean_pct": type_mean,
                "type_accuracy_std_pct": type_std,
                "inference_time_mean_ms_per_sample": time_mean,
                "inference_time_std_ms_per_sample": time_std,
                "spike_density_mean_pct": density_mean,
                "spike_density_std_pct": density_std,
                "synops_mean_per_sample": synops_mean,
                "synops_std_per_sample": synops_std,
            }
        )

    return summary


def print_paper_summary(summary: list[dict[str, object]]) -> None:
    """Print the repeated-seed table in the same metric layout used by the paper."""

    print()
    print("Paper-style repeated-seed summary (mean +/- sample SD)")
    print(
        f"{'Model':<8} {'Accuracy (%)':>25} {'Type Acc. (%)':>25} "
        f"{'Time (ms/S)':>25} {'Spike Density (%)':>25} {'SynOps/S':>25}"
    )
    print("-" * 142)

    for row in summary:
        accuracy = format_mean_std(
            float(row["accuracy_mean_pct"]),
            float(row["accuracy_std_pct"]),
        )
        type_accuracy = format_mean_std(
            float(row["type_accuracy_mean_pct"]),
            float(row["type_accuracy_std_pct"]),
        )
        time_ms = format_mean_std(
            float(row["inference_time_mean_ms_per_sample"]),
            float(row["inference_time_std_ms_per_sample"]),
        )
        spike_density = format_mean_std(
            float(row["spike_density_mean_pct"]),
            float(row["spike_density_std_pct"]),
        )
        synops = format_mean_std(
            float(row["synops_mean_per_sample"]),
            float(row["synops_std_per_sample"]),
        )

        print(
            f"{str(row['model']):<8} "
            f"{accuracy:>25} "
            f"{type_accuracy:>25} "
            f"{time_ms:>25} "
            f"{spike_density:>25} "
            f"{synops:>25}"
        )


def save_results(
    rows: list[dict[str, object]],
    summary: list[dict[str, object]],
    output_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    """Save individual and repeated-seed summary results as CSV and NPZ files."""

    output_dir.mkdir(parents=True, exist_ok=True)

    individual_csv = output_dir / "run_seeds_inference.csv"
    individual_npz = output_dir / "run_seeds_inference.npz"
    summary_csv = output_dir / "run_seeds_inference_summary.csv"
    summary_npz = output_dir / "run_seeds_inference_summary.npz"

    individual_fields = [
        "seed",
        "model",
        "width",
        "parameter_count",
        "accuracy_pct",
        "type_accuracy_pct",
        "spike_density_pct",
        "mean_isi_steps",
        "mean_spikes_per_sample",
        "synops_per_sample",
        "inference_time_s",
        "inference_time_ms_per_sample",
        "device",
        "kept_samples",
        "skipped_samples",
        "split",
        "checkpoint",
    ]

    with individual_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=individual_fields)
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        individual_npz,
        seed=np.asarray([row["seed"] for row in rows], dtype=np.int64),
        model=np.asarray([row["model"] for row in rows], dtype=object),
        width=np.asarray([row["width"] for row in rows], dtype=np.int64),
        parameter_count=np.asarray(
            [row["parameter_count"] for row in rows], dtype=np.int64
        ),
        accuracy_pct=np.asarray(
            [row["accuracy_pct"] for row in rows], dtype=np.float64
        ),
        type_accuracy_pct=np.asarray(
            [row["type_accuracy_pct"] for row in rows], dtype=np.float64
        ),
        spike_density_pct=np.asarray(
            [row["spike_density_pct"] for row in rows], dtype=np.float64
        ),
        mean_isi_steps=np.asarray(
            [row["mean_isi_steps"] for row in rows], dtype=np.float64
        ),
        mean_spikes_per_sample=np.asarray(
            [row["mean_spikes_per_sample"] for row in rows], dtype=np.float64
        ),
        synops_per_sample=np.asarray(
            [row["synops_per_sample"] for row in rows], dtype=np.float64
        ),
        inference_time_s=np.asarray(
            [row["inference_time_s"] for row in rows], dtype=np.float64
        ),
        inference_time_ms_per_sample=np.asarray(
            [row["inference_time_ms_per_sample"] for row in rows], dtype=np.float64
        ),
        device=np.asarray([row["device"] for row in rows], dtype=object),
        kept_samples=np.asarray(
            [row["kept_samples"] for row in rows], dtype=np.int64
        ),
        skipped_samples=np.asarray(
            [row["skipped_samples"] for row in rows], dtype=np.int64
        ),
        split=np.asarray([row["split"] for row in rows], dtype=object),
        checkpoint=np.asarray([row["checkpoint"] for row in rows], dtype=object),
    )

    summary_fields = [
        "model",
        "n_seeds",
        "accuracy_mean_pct",
        "accuracy_std_pct",
        "type_accuracy_mean_pct",
        "type_accuracy_std_pct",
        "inference_time_mean_ms_per_sample",
        "inference_time_std_ms_per_sample",
        "spike_density_mean_pct",
        "spike_density_std_pct",
        "synops_mean_per_sample",
        "synops_std_per_sample",
    ]

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    np.savez_compressed(
        summary_npz,
        model=np.asarray([row["model"] for row in summary], dtype=object),
        n_seeds=np.asarray([row["n_seeds"] for row in summary], dtype=np.int64),
        accuracy_mean_pct=np.asarray(
            [row["accuracy_mean_pct"] for row in summary], dtype=np.float64
        ),
        accuracy_std_pct=np.asarray(
            [row["accuracy_std_pct"] for row in summary], dtype=np.float64
        ),
        type_accuracy_mean_pct=np.asarray(
            [row["type_accuracy_mean_pct"] for row in summary], dtype=np.float64
        ),
        type_accuracy_std_pct=np.asarray(
            [row["type_accuracy_std_pct"] for row in summary], dtype=np.float64
        ),
        inference_time_mean_ms_per_sample=np.asarray(
            [row["inference_time_mean_ms_per_sample"] for row in summary],
            dtype=np.float64,
        ),
        inference_time_std_ms_per_sample=np.asarray(
            [row["inference_time_std_ms_per_sample"] for row in summary],
            dtype=np.float64,
        ),
        spike_density_mean_pct=np.asarray(
            [row["spike_density_mean_pct"] for row in summary], dtype=np.float64
        ),
        spike_density_std_pct=np.asarray(
            [row["spike_density_std_pct"] for row in summary], dtype=np.float64
        ),
        synops_mean_per_sample=np.asarray(
            [row["synops_mean_per_sample"] for row in summary], dtype=np.float64
        ),
        synops_std_per_sample=np.asarray(
            [row["synops_std_per_sample"] for row in summary], dtype=np.float64
        ),
    )

    return individual_csv, individual_npz, summary_csv, summary_npz


def main() -> None:
    """Run inference across the standard model and all requested seeded checkpoints."""
    
    install_numpy_pickle_compatibility()

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the newest standard base-width checkpoints and newest S#-tagged "
            "base-width checkpoints on their matching test splits."
        )
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seeds to evaluate (default: 0 1 2 3 4). Seed 0 uses the standard split/checkpoint.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=DEFAULT_MODELS,
        default=DEFAULT_MODELS,
        help="Models to evaluate (default: all five).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Inference batch size (default: 128).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device such as cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--standard-split",
        default=None,
        help="Seed-0 split path (default: data/splits/split.npz).",
    )
    parser.add_argument(
        "--split-dir",
        default=None,
        help="Directory containing split_S#.npz files (default: data/splits).",
    )
    parser.add_argument(
        "--spike-dir",
        default=None,
        help="Spike-train root (default: data/spike_trains).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: analysis/scripts/run_seeds_inference).",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds contains duplicate values.")
    if any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must contain nonnegative integers.")

    seeds = list(args.seeds)
    models = list(dict.fromkeys(args.models))

    root = find_project_root(Path(__file__))
    analysis_dir = root / "analysis"
    sys.path.insert(0, str(analysis_dir))

    from data import load_spikes_npz, load_test_dataset

    standard_split = Path(args.standard_split) if args.standard_split else None
    split_dir = Path(args.split_dir) if args.split_dir else None
    spike_root = (
        Path(args.spike_dir).resolve()
        if args.spike_dir
        else root / "data" / "spike_trains"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else root / "analysis" / "scripts" / "run_seeds_inference"
    )

    device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device_name = device_description(device)
    warm_up_device(device)

    sources = classifier_paths(root)
    rows: list[dict[str, object]] = []

    print(f"Project root: {root}")
    print(f"Seeds:        {seeds}")
    print(f"Models:       {models}")
    print(f"Hidden width: {WIDTH}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Device:       {device_name}")

    total_runs = len(seeds) * len(models)
    run_number = 0

    for seed in seeds:
        split_path = split_path_for_seed(root, seed, standard_split, split_dir)
        if not split_path.is_file():
            raise FileNotFoundError(f"Split file not found for seed {seed}: {split_path}")

        stored_seed = split_seed(split_path)
        if stored_seed is not None and stored_seed != seed:
            raise RuntimeError(
                f"Split {split_path} reports seed {stored_seed}, expected seed {seed}."
            )

        dataset = load_test_dataset(split_path, spike_root)
        if len(dataset.samples) == 0:
            raise RuntimeError(f"Seed-{seed} test split contains no available samples.")

        print()
        print("=" * 78)
        print(f"Loading seed {seed} test split: {split_path}")
        print(f"Test samples: {len(dataset.samples)}")
        print("=" * 78)

        spikes = [load_spikes_npz(sample.path) for sample in dataset.samples]
        labels = dataset.labels

        for model_name in models:
            run_number += 1
            source_path = sources[model_name]
            model_dir = source_path.parent / "Models"

            if seed == 0:
                checkpoint = find_latest_checkpoint(model_dir, WIDTH)
            else:
                checkpoint = find_latest_seed_checkpoint(model_dir, seed)

            print()
            print("-" * 78)
            print(
                f"Run {run_number}/{total_runs}: {model_name} | seed={seed} | width={WIDTH}"
            )
            print(f"Split:      {split_path.name}")
            print(f"Checkpoint: {checkpoint.name}")

            model = load_checkpoint_model(
                model_name,
                source_path,
                checkpoint,
                WIDTH,
            )
            params = parameter_count(model)

            y_true, y_pred, skipped, elapsed = inference(
                model,
                model_name,
                spikes,
                labels,
                batch_size=args.batch_size,
                device=device,
            )

            acc = accuracy(y_true, y_pred)
            type_acc = type_accuracy(y_true, y_pred)
            spike_density, mean_isi, msps, synops = spike_activity_metrics(
                model,
                model_name,
                spikes,
                batch_size=args.batch_size,
                device=device,
            )

            time_ms_per_sample = (
                elapsed * 1000.0 / len(y_true)
                if len(y_true)
                else float("nan")
            )

            row = {
                "seed": seed,
                "model": model_name,
                "width": WIDTH,
                "parameter_count": params,
                "accuracy_pct": acc * 100.0,
                "type_accuracy_pct": type_acc * 100.0,
                "spike_density_pct": spike_density * 100.0,
                "mean_isi_steps": mean_isi,
                "mean_spikes_per_sample": msps,
                "synops_per_sample": synops,
                "inference_time_s": elapsed,
                "inference_time_ms_per_sample": time_ms_per_sample,
                "device": device_name,
                "kept_samples": len(y_true),
                "skipped_samples": skipped,
                "split": str(split_path.resolve()),
                "checkpoint": str(checkpoint.resolve()),
            }
            rows.append(row)

            spike_density_text = (
                "N/A"
                if np.isnan(spike_density)
                else f"{spike_density * 100.0:.5f}%"
            )
            mean_isi_text = (
                "N/A" if np.isnan(mean_isi) else f"{mean_isi:.5f} steps"
            )
            msps_text = "N/A" if np.isnan(msps) else f"{msps:,.5f}"
            synops_text = "N/A" if np.isnan(synops) else f"{synops:,.5f}"

            print(
                f"Parameters:    {params:,}\n"
                f"Accuracy:      {acc * 100.0:.5f}%\n"
                f"Type accuracy: {type_acc * 100.0:.5f}%\n"
                f"Spike density: {spike_density_text}\n"
                f"Mean ISI:      {mean_isi_text}\n"
                f"MSPS:          {msps_text}\n"
                f"SynOps/sample: {synops_text}\n"
                f"Inference:     {elapsed:.5f} s total\n"
                f"Kept/skipped:  {len(y_true)}/{skipped}"
            )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del spikes, labels, dataset

    print_individual_results(rows)
    summary = summarize_rows(rows, models)
    print_paper_summary(summary)

    individual_csv, individual_npz, summary_csv, summary_npz = save_results(
        rows,
        summary,
        output_dir,
    )

    print()
    print(f"Saved individual CSV: {individual_csv}")
    print(f"Saved individual NPZ: {individual_npz}")
    print(f"Saved summary CSV:    {summary_csv}")
    print(f"Saved summary NPZ:    {summary_npz}")


if __name__ == "__main__":
    main()
