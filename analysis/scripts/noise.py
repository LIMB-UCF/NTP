"""
Noise robustness inference for processed tactile data.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))

from data import INPUT_SIZE, NUM_CLASSES, TEXTURE_LABELS
from inference import (
    WINDOW_SIZE,
    STRIDE,
    get_device,
    load_model,
    predict_prepared_batch,
    rate_features_from_spikes,
)
from neuromorphic_encoding import TARGET_HZ, izhikevich_encoding, resample_unique


SEED = 0
NOISE_FRACTIONS = [0.10, 0.15, 0.20, 0.25]
BATCH_SIZE = 128
MODEL_TYPES = ["SNN", "tSNN", "FS-SNN", "FS-tSNN", "ANN"]
SNN_MODEL_TYPES = ["SNN", "tSNN", "FS-SNN", "FS-tSNN"]
STANDARD_WEIGHTS_RE = re.compile(r"^Weights_\d{8}_\d{6}\.pt$")
CLASS_TO_TYPE = np.asarray(
    [
        0 if texture == "000"
        else 1 if texture.startswith("00")
        else 2 if texture.startswith("01")
        else 3 if texture.startswith("02")
        else 4
        for texture in TEXTURE_LABELS
    ],
    dtype=np.int64,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def project_root() -> Path:
    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / "analysis").is_dir() and (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate the project root.")


def latest_standard_weights(model_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in model_dir.glob("Weights_*.pt")
        if path.is_file() and STANDARD_WEIGHTS_RE.fullmatch(path.name)
    )
    if not candidates:
        raise FileNotFoundError(f"No untagged standard checkpoint found in {model_dir}")
    return candidates[-1]


def load_seed_zero_test_files(split_path: Path) -> list[str]:
    with np.load(split_path, allow_pickle=True) as split:
        if "seed" not in split:
            raise RuntimeError(f"Split does not record its seed: {split_path}")
        split_seed = int(np.asarray(split["seed"]).reshape(-1)[0])
        if split_seed != SEED:
            raise RuntimeError(
                f"Expected the standard seed-{SEED} split, but {split_path} records seed {split_seed}."
            )
        if "test_files" not in split:
            raise RuntimeError(f"Split does not contain test_files: {split_path}")
        return [str(path) for path in split["test_files"].tolist()]


def processed_path_from_split_entry(processed_root: Path, split_entry: str) -> Path:
    spike_path = Path(split_entry.replace("\\", "/"))
    texture_dir = next(
        (part for part in spike_path.parts if part.startswith("Texture")),
        spike_path.parent.name,
    )
    processed_name = spike_path.name.replace("SpikeTrains", "Data", 1)
    processed_name = str(Path(processed_name).with_suffix(".csv"))
    path = processed_root / texture_dir / processed_name
    if not path.is_file():
        raise FileNotFoundError(f"Processed test sample not found: {path}")
    return path


def label_from_split_entry(split_entry: str) -> int:
    match = re.search(r"Texture\((\d{3})\)", Path(split_entry.replace("\\", "/")).name)
    if match is None:
        raise ValueError(f"Could not parse texture from {split_entry}")
    return TEXTURE_LABELS.index(match.group(1))


def encode_noisy_csv(csv_path: Path, rng: np.random.Generator, noise_fraction: float) -> np.ndarray:
    df = pd.read_csv(csv_path, header=None)
    sensors = df.iloc[:, :10].to_numpy(float)
    time_s = df.iloc[:, 10].to_numpy(float)
    sensors = sensors * (1.0 + rng.uniform(-noise_fraction, noise_fraction, size=sensors.shape))
    duration_s = float(time_s.max())
    target_steps = int(round(duration_s * TARGET_HZ))
    if target_steps == 0:
        return np.zeros((0, INPUT_SIZE), dtype=np.uint8)
    t_target = np.linspace(0.0, duration_s, num=target_steps, endpoint=True)
    current = np.vstack(
        [
            resample_unique(sensors[:, channel], time_s, t_target)
            for channel in range(sensors.shape[1])
        ]
    ).T
    return izhikevich_encoding(current)[:, :INPUT_SIZE]


def load_ann(trainer_path: Path, weights_path: Path) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("noise_ann_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import ANN trainer: {trainer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ANN(INPUT_SIZE, 1000, 1000, NUM_CLASSES)
    checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint)
    return model


def predict_ann_batch(
    model: torch.nn.Module,
    spikes_batch: list[np.ndarray],
    device: torch.device,
) -> list[np.ndarray]:
    windows_by_sample = [
        rate_features_from_spikes(spikes, window_size=WINDOW_SIZE, stride=STRIDE).astype(
            np.float32,
            copy=False,
        )
        for spikes in spikes_batch
    ]
    counts = [windows.shape[0] for windows in windows_by_sample]
    x = torch.from_numpy(np.concatenate(windows_by_sample, axis=0)).to(device, non_blocking=True)
    with torch.inference_mode():
        scores = model(x).detach().cpu().numpy()
    outputs: list[np.ndarray] = []
    offset = 0
    for count in counts:
        outputs.append(scores[offset:offset + count].mean(axis=0))
        offset += count
    return outputs


def run_model(
    model_type: str,
    model: torch.nn.Module,
    noisy_spikes: list[np.ndarray],
    labels: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    model.eval()
    model.to(device)
    kept_indices: list[int] = []
    skipped_indices: list[int] = []
    scores: list[np.ndarray] = []

    for start in range(0, len(noisy_spikes), BATCH_SIZE):
        batch = noisy_spikes[start:start + BATCH_SIZE]
        if model_type == "ANN":
            batch_scores = predict_ann_batch(model, batch, device)
        else:
            batch_scores = predict_prepared_batch(
                model,
                model_type,
                batch,
                device=device,
                window_size=WINDOW_SIZE,
                stride=STRIDE,
            )
        for local_index, sample_scores in enumerate(batch_scores):
            index = start + local_index
            if sample_scores is None:
                skipped_indices.append(index)
            else:
                kept_indices.append(index)
                scores.append(sample_scores)

    kept = np.asarray(kept_indices, dtype=np.int64)
    skipped = np.asarray(skipped_indices, dtype=np.int64)
    score_array = np.stack(scores, axis=0) if scores else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    y_true = labels[kept]
    y_pred = np.argmax(score_array, axis=1).astype(np.int64) if scores else np.zeros((0,), dtype=np.int64)
    accuracy = float(np.mean(y_true == y_pred)) if y_true.size else float("nan")
    type_accuracy = (
        float(np.mean(CLASS_TO_TYPE[y_true] == CLASS_TO_TYPE[y_pred]))
        if y_true.size
        else float("nan")
    )
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "kept_indices": kept,
        "skipped_indices": skipped,
        "y_true": y_true,
        "y_pred": y_pred,
        "scores": score_array,
        "accuracy": accuracy,
        "type_accuracy": type_accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run noisy processed-data inference on standard models.")
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = project_root()
    analysis_dir = root / "analysis"
    classifiers_dir = analysis_dir / "classifiers"
    processed_root = Path(args.processed_dir).resolve() if args.processed_dir else root / "data" / "processed"
    split_path = Path(args.split).resolve() if args.split else root / "data" / "splits" / "split.npz"
    output_path = Path(args.output).resolve() if args.output else Path(__file__).resolve().parent / "noise_array" / "noise_array.npz"
    device = get_device(args.device)

    set_seed(SEED)
    test_files = load_seed_zero_test_files(split_path)
    labels = np.asarray([label_from_split_entry(path) for path in test_files], dtype=np.int64)
    processed_files = [processed_path_from_split_entry(processed_root, path) for path in test_files]
    print(f"Device: {device}")
    print(f"Processed root: {processed_root}")
    print(f"Split: {split_path}")
    print(f"Seed: {SEED}")
    print(f"Noise levels: {[int(fraction * 100) for fraction in NOISE_FRACTIONS]}%")
    print(f"Test samples: {len(test_files)}")

    weights = {
        model_type: latest_standard_weights(classifiers_dir / model_type / "Models")
        for model_type in MODEL_TYPES
    }

    print("Selected checkpoints:")
    for model_type in MODEL_TYPES:
        print(f"  {model_type}: {weights[model_type].name}")

    models = {
        model_type: load_model(weights[model_type], model_type)
        for model_type in SNN_MODEL_TYPES
    }
    models["ANN"] = load_ann(classifiers_dir / "ANN" / "ANN.py", weights["ANN"])

    saved: dict[str, np.ndarray] = {
        "seed": np.asarray([SEED], dtype=np.int64),
        "noise_fractions": np.asarray(NOISE_FRACTIONS, dtype=np.float64),
        "test_files": np.asarray(test_files, dtype=object),
        "processed_files": np.asarray([str(path) for path in processed_files], dtype=object),
        "labels": labels,
        "model_types": np.asarray(MODEL_TYPES, dtype=object),
        "weights": np.asarray([str(weights[model_type]) for model_type in MODEL_TYPES], dtype=object),
    }

    for noise_fraction in NOISE_FRACTIONS:
        noise_percent = int(round(noise_fraction * 100))
        rng = np.random.default_rng(SEED)
        print(f"Noise: ±{noise_percent}%")
        print("Encoding noisy test data...")
        noisy_spikes = [
            encode_noisy_csv(path, rng, noise_fraction)
            for path in processed_files
        ]
        if any(spikes.shape[0] == 0 for spikes in noisy_spikes):
            raise RuntimeError("At least one noisy processed sample encoded to zero time steps.")

        print("Inference results:")
        for model_type in MODEL_TYPES:
            result = run_model(model_type, models[model_type], noisy_spikes, labels, device)
            key = model_type.replace("-", "_")
            prefix = f"N{noise_percent}_{key}"
            saved[f"{prefix}_kept_indices"] = result["kept_indices"]
            saved[f"{prefix}_skipped_indices"] = result["skipped_indices"]
            saved[f"{prefix}_y_true"] = result["y_true"]
            saved[f"{prefix}_y_pred"] = result["y_pred"]
            saved[f"{prefix}_scores"] = result["scores"]
            saved[f"{prefix}_accuracy"] = np.asarray([result["accuracy"]], dtype=np.float64)
            saved[f"{prefix}_type_accuracy"] = np.asarray([result["type_accuracy"]], dtype=np.float64)
            print(
                f"  {model_type}: accuracy={result['accuracy'] * 100:.2f}% | "
                f"type={result['type_accuracy'] * 100:.2f}% | "
                f"kept={len(result['kept_indices'])} | skipped={len(result['skipped_indices'])}"
            )
        print()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **saved)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
