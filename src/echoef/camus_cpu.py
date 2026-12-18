"""Compact CPU video regression experiment on public CAMUS half-sequences.

This is a separate model from the EchoNet R(2+1)D pipeline. It uses one 4CH
ED-to-ES sequence per patient and the patient-level CAMUS split.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from collections import defaultdict
from pathlib import Path

FRAMES = 16
SIZE = 64
SHARD_COUNTS = {"train": 8, "validation": 1, "test": 2}
PATIENT_COUNTS = {"train": 400, "validation": 50, "test": 50}


def load_split(raw_dir: Path, split: str):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    shards = sorted(raw_dir.glob(f"{split}-*.parquet"))
    if len(shards) != SHARD_COUNTS[split]:
        raise FileNotFoundError(f"Expected {SHARD_COUNTS[split]} {split} CAMUS shards in {raw_dir}, found {len(shards)}")
    sequences = defaultdict(dict)
    labels = {}
    frame_counts = {}
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=64, columns=[
            "image", "patient_id", "view", "split", "source", "frame_index", "n_frames", "ef"
        ]):
            for row in batch.to_pylist():
                if row["view"] != "4CH" or row["source"] != "half_sequence":
                    continue
                if row["split"] != split:
                    raise ValueError(f"Split mismatch in {shard}")
                patient = row["patient_id"]
                frame = int(row["frame_index"])
                if frame in sequences[patient]:
                    raise ValueError(f"Duplicate {patient} frame {frame}")
                with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
                    image = source.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                    sequences[patient][frame] = np.asarray(image, dtype=np.uint8)
                ef = float(row["ef"])
                if patient in labels and labels[patient] != ef:
                    raise ValueError(f"Conflicting EF for {patient}")
                labels[patient] = ef
                frame_counts[patient] = int(row["n_frames"])
        print(f"Processed {shard.name}", flush=True)
    patients = sorted(sequences)
    if len(patients) != PATIENT_COUNTS[split]:
        raise ValueError(f"Expected {PATIENT_COUNTS[split]} {split} patients, found {len(patients)}")
    videos = []
    for patient in patients:
        expected = frame_counts[patient]
        frames = sequences[patient]
        if sorted(frames) != list(range(expected)):
            raise ValueError(f"Incomplete sequence for {patient}: {len(frames)}/{expected} frames")
        positions = np.linspace(0, expected - 1, FRAMES).round().astype(int)
        videos.append(np.stack([frames[int(position)] for position in positions]))
    return np.stack(videos), np.asarray([labels[p] for p in patients], np.float32), patients


def cache_split(raw_dir: Path, cache_dir: Path, split: str):
    import numpy as np

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"camus_4ch_{split}.npz"
    if cache.exists():
        with np.load(cache) as data:
            if len(data["patients"]) != PATIENT_COUNTS[split]:
                raise ValueError(f"Incomplete {split} cache: {cache}")
            return data["videos"], data["ef"], data["patients"].tolist()
    videos, labels, patients = load_split(raw_dir, split)
    np.savez_compressed(cache, videos=videos, ef=labels, patients=np.asarray(patients))
    return videos, labels, patients


def make_model():
    import torch

    return torch.nn.Sequential(
        torch.nn.Conv3d(1, 8, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
        torch.nn.BatchNorm3d(8), torch.nn.ReLU(),
        torch.nn.MaxPool3d((1, 2, 2)),
        torch.nn.Conv3d(8, 16, 3, stride=(2, 2, 2), padding=1),
        torch.nn.BatchNorm3d(16), torch.nn.ReLU(),
        torch.nn.Conv3d(16, 32, 3, stride=(2, 2, 2), padding=1),
        torch.nn.BatchNorm3d(32), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(),
        torch.nn.Linear(32, 1),
    )


def as_tensor(videos, pixel_mean, pixel_std):
    import torch

    x = torch.from_numpy(videos.copy()).float().div_(255.0)
    x.sub_(pixel_mean).div_(pixel_std)
    return x.unsqueeze(1)


def calculate_mae(predictions, labels):
    import numpy as np

    return float(np.abs(predictions - labels).mean())


def run_model(model, x, batch_size):
    import numpy as np
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            outputs.append(model(x[start:start + batch_size]).flatten().numpy())
    return np.concatenate(outputs)


def train(args):
    import numpy as np
    import torch

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size and patience must be positive")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    train_videos, train_ef, train_patients = cache_split(args.raw_dir, args.cache_dir, "train")
    val_videos, val_ef, val_patients = cache_split(args.raw_dir, args.cache_dir, "validation")
    if set(train_patients) & set(val_patients):
        raise ValueError("Patient overlap between train and validation")
    pixel_mean = float(train_videos.mean() / 255.0)
    pixel_std = max(float(train_videos.std() / 255.0), 1e-6)
    target_mean = float(train_ef.mean())
    target_std = max(float(train_ef.std()), 1e-6)
    x_train = as_tensor(train_videos, pixel_mean, pixel_std)
    x_val = as_tensor(val_videos, pixel_mean, pixel_std)
    y_train = torch.from_numpy((train_ef - target_mean) / target_std)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best = float("inf")
    stale = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train))
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            prediction = model(x_train[indices]).flatten()
            loss = torch.nn.functional.mse_loss(prediction, y_train[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        val_prediction = run_model(model, x_val, args.batch_size) * target_std + target_mean
        val_mae = calculate_mae(val_prediction, val_ef)
        row = {"epoch": epoch, "train_scaled_mse": total_loss / len(order), "validation_mae_pp": val_mae}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_mae < best:
            best = val_mae
            stale = 0
            torch.save({
                "format": "camus_cpu_v1", "state_dict": model.state_dict(),
                "pixel_mean": pixel_mean, "pixel_std": pixel_std,
                "target_mean": target_mean, "target_std": target_std,
                "epoch": epoch, "validation_mae_pp": val_mae,
                "frames": FRAMES, "size": SIZE, "view": "4CH",
                "train_patients": train_patients, "validation_patients": val_patients,
            }, args.output_dir / "best_camus_cpu.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after {epoch} epochs", flush=True)
                break
    baseline_mae = calculate_mae(np.full_like(val_ef, target_mean), val_ef)
    report = {
        "model": "compact 3D CNN (CPU)", "dataset": "MedOtter/CAMUS half_sequence",
        "view": "4CH", "train_patients": len(train_patients), "validation_patients": len(val_patients),
        "best_validation_mae_pp": best, "train_mean_baseline_validation_mae_pp": baseline_mae,
        "history": history,
        "note": "Research experiment on CAMUS. This is not the EchoNet R(2+1)D model or a clinical EF estimator.",
    }
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2), flush=True)


def evaluate(args):
    import numpy as np
    import torch

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    videos, labels, patients = cache_split(args.raw_dir, args.cache_dir, "test")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "camus_cpu_v1":
        raise ValueError("Expected a CAMUS CPU checkpoint")
    if set(patients) & (set(checkpoint["train_patients"]) | set(checkpoint["validation_patients"])):
        raise ValueError("Patient overlap with training or validation")
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"])
    x = as_tensor(videos, checkpoint["pixel_mean"], checkpoint["pixel_std"])
    predictions = run_model(model, x, args.batch_size) * checkpoint["target_std"] + checkpoint["target_mean"]
    baseline = np.full_like(labels, checkpoint["target_mean"])
    model_errors = np.abs(predictions - labels)
    baseline_errors = np.abs(baseline - labels)
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, len(labels), size=(10000, len(labels)))
    model_bootstrap = model_errors[resamples].mean(axis=1)
    gain_bootstrap = (baseline_errors - model_errors)[resamples].mean(axis=1)
    report = {
        "split": "test", "patients": len(patients),
        "test_mae_pp": calculate_mae(predictions, labels),
        "train_mean_baseline_test_mae_pp": calculate_mae(baseline, labels),
        "model_mae_95pct_bootstrap_ci_pp": np.quantile(model_bootstrap, [0.025, 0.975]).tolist(),
        "baseline_minus_model_mae_95pct_bootstrap_ci_pp": np.quantile(gain_bootstrap, [0.025, 0.975]).tolist(),
        "checkpoint_epoch": checkpoint["epoch"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "test_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    import csv
    with (args.output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "EF", "PredictedEF", "AbsoluteError", "TrainMeanBaselineEF"])
        for patient, ef, prediction in zip(patients, labels, predictions, strict=True):
            writer.writerow([patient, float(ef), float(prediction), float(abs(prediction - ef)), checkpoint["target_mean"]])
    print(json.dumps(report, indent=2), flush=True)


def predict(args):
    import cv2
    import numpy as np
    import torch

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "camus_cpu_v1":
        raise ValueError("Expected a CAMUS CPU checkpoint")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No decodable frames in {args.video}")
    positions = np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)
    sampled = np.stack([frames[int(position)] for position in positions])[None, ...]
    x = as_tensor(sampled, checkpoint["pixel_mean"], checkpoint["pixel_std"])
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"])
    ef = float(run_model(model, x, 1)[0] * checkpoint["target_std"] + checkpoint["target_mean"])
    print(json.dumps({"video": str(args.video), "predicted_ef_percent": ef,
                      "source_frames": len(frames), "model": "camus_cpu_v1"}, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compact CPU EF regression on CAMUS 4CH half-sequences")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "predict"):
        sub = commands.add_parser(name)
        if name == "train":
            sub.add_argument("--raw-dir", type=Path, default=Path("data/camus/raw"))
            sub.add_argument("--cache-dir", type=Path, default=Path("data/camus/cache"))
            sub.add_argument("--output-dir", type=Path, default=Path("runs/camus_cpu"))
            sub.add_argument("--batch-size", type=int, default=16)
            sub.add_argument("--epochs", type=int, default=30)
            sub.add_argument("--patience", type=int, default=8)
            sub.add_argument("--lr", type=float, default=1e-3)
            sub.add_argument("--seed", type=int, default=42)
            sub.set_defaults(func=train)
        elif name == "evaluate":
            sub.add_argument("--raw-dir", type=Path, default=Path("data/camus/raw"))
            sub.add_argument("--cache-dir", type=Path, default=Path("data/camus/cache"))
            sub.add_argument("--output-dir", type=Path, default=Path("runs/camus_cpu"))
            sub.add_argument("--batch-size", type=int, default=16)
            sub.add_argument("--checkpoint", type=Path, default=Path("runs/camus_cpu/best_camus_cpu.pt"))
            sub.set_defaults(func=evaluate)
        else:
            sub.add_argument("--checkpoint", type=Path, default=Path("runs/camus_cpu/best_camus_cpu.pt"))
            sub.add_argument("--video", type=Path, required=True, help="A four-chamber ultrasound AVI or MP4")
            sub.set_defaults(func=predict)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
