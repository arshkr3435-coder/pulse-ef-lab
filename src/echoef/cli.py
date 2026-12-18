"""Command line entry points for training and evaluating EchoNet-Dynamic."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .core import (
    CLIP_SPAN,
    compute_stats,
    load_video,
    mae,
    make_model,
    mean_baseline,
    normalize,
    predict_video,
    read_filelist,
    sample_clip,
    select_split,
    video_path,
)


class TrainingDataset:
    def __init__(self, records, video_dir: Path, mean, std):
        self.records = records
        self.video_dir = video_dir
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]
        video = normalize(load_video(video_path(self.video_dir, record.filename)), self.mean, self.std)
        start = random.randint(0, max(video.shape[1] - CLIP_SPAN, 0))
        clip = sample_clip(video, start)
        return torch.from_numpy(clip), torch.tensor(record.ef, dtype=torch.float32)


def device_for(name: str):
    import torch

    if name == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("Training/inference requires a CUDA GPU by default; pass --device cpu for a slow smoke run")
        name = "cuda"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_payload(model, mean, std, baseline, epoch, val_mae):
    return {
        "format_version": 1,
        "model_state": model.state_dict(),
        "mean": mean,
        "std": std,
        "train_mean_ef": baseline,
        "epoch": epoch,
        "val_mae": val_mae,
        "clip_length": 32,
        "clip_period": 2,
        "image_size": 112,
    }


def save_checkpoint(path: Path, payload):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    if (payload.get("clip_length"), payload.get("clip_period"), payload.get("image_size")) != (32, 2, 112):
        raise ValueError("Checkpoint preprocessing does not match this app")
    model = make_model(pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload


def evaluate_records(model, records, video_dir, mean, std, n_clips, device, clip_batch_size):
    predictions = []
    for i, record in enumerate(records, start=1):
        video = load_video(video_path(video_dir, record.filename))
        pred = predict_video(model, video, mean, std, n_clips, device, clip_batch_size)
        predictions.append(pred)
        if i % 50 == 0 or i == len(records):
            print(f"Evaluated {i}/{len(records)} videos", flush=True)
    return predictions


def train(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    if args.epochs < 1 or args.batch_size < 1 or args.n_clips < 1 or args.workers < 0 or args.lr <= 0:
        raise ValueError("epochs, batch-size, n-clips and lr must be positive; workers must be nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Training output directory is not empty: {args.output_dir}")
    device = device_for(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    records = read_filelist(args.filelist, skip_test=True)
    train_rows = select_split(records, "TRAIN")
    val_rows = select_split(records, "VAL")
    baseline = mean_baseline(train_rows)
    print(f"Official splits: TRAIN={len(train_rows)}, VAL={len(val_rows)}. TEST is reserved for explicit final evaluation.")
    print("Computing channel statistics from TRAIN videos only...", flush=True)
    mean, std = compute_stats(train_rows, args.video_dir, args.stat_samples, args.seed)
    print(f"RGB mean={mean}; std={std}")
    print("Loading R(2+1)D with Kinetics-400 weights..." if not args.no_pretrained else "Loading R(2+1)D without pretrained weights...")
    model = make_model(pretrained=not args.no_pretrained).to(device)
    loader = DataLoader(
        TrainingDataset(train_rows, args.video_dir, mean, std),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "run.json", {
        "filelist": str(args.filelist.resolve()), "video_dir": str(args.video_dir.resolve()),
        "train_count": len(train_rows), "val_count": len(val_rows),
        "train_mean_ef": baseline, "mean": mean, "std": std,
        "pretrained": not args.no_pretrained, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "n_clips": args.n_clips,
    })
    history_path = args.output_dir / "history.csv"
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        items = 0
        for clips, targets in loader:
            clips = clips.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(clips).flatten()
            loss = torch.nn.functional.mse_loss(predictions, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.shape[0]
            items += targets.shape[0]
        val_predictions = evaluate_records(model, val_rows, args.video_dir, mean, std, args.n_clips, device, args.clip_batch_size)
        val_error = mae(val_predictions, [record.ef for record in val_rows])
        baseline_error = mae([baseline] * len(val_rows), [record.ef for record in val_rows])
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if epoch == 1:
                writer.writerow(["epoch", "train_mse", "val_mae", "val_baseline_mae"])
            writer.writerow([epoch, loss_sum / items, val_error, baseline_error])
        print(f"Epoch {epoch}/{args.epochs}: train MSE={loss_sum / items:.3f}; VAL MAE={val_error:.3f} pp; mean baseline MAE={baseline_error:.3f} pp", flush=True)
        if val_error < best:
            best = val_error
            save_checkpoint(args.output_dir / "best.pt", checkpoint_payload(model, mean, std, baseline, epoch, val_error))
            print("Saved best.pt", flush=True)
    save_json(args.output_dir / "summary.json", {
        "best_val_mae_pp": best, "val_baseline_mae_pp": baseline_error,
        "published_reference_mae_pp": 4.1,
        "reference_note": "The upstream EF evaluation uses all possible clip starts; this run uses a configurable number of evenly spaced clips and is not an identical protocol.",
    })


def evaluate(args):
    device = device_for(args.device)
    records = read_filelist(args.filelist)
    rows = select_split(records, args.split)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    predictions = evaluate_records(model, rows, args.video_dir, checkpoint["mean"], checkpoint["std"], args.n_clips, device, args.clip_batch_size)
    targets = [record.ef for record in rows]
    baseline = checkpoint["train_mean_ef"]
    result = {
        "split": args.split, "count": len(rows), "model_mae_pp": mae(predictions, targets),
        "train_mean_baseline_mae_pp": mae([baseline] * len(rows), targets),
        "train_mean_ef": baseline, "n_clips": args.n_clips,
        "published_reference_mae_pp": 4.1,
        "reference_note": "The upstream EF evaluation uses all possible clip starts; this evaluation uses evenly spaced clips.",
    }
    output = args.output or args.checkpoint.parent / f"{args.split.lower()}_predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["FileName", "Split", "EF", "PredictedEF", "AbsoluteError", "TrainMeanBaselineEF"])
        for record, pred in zip(rows, predictions, strict=True):
            writer.writerow([record.filename, record.split, record.ef, pred, abs(pred - record.ef), baseline])
    save_json(output.with_suffix(".json"), result)
    print(json.dumps(result, indent=2))
    print(f"Saved {output} and {output.with_suffix('.json')}")


def predict(args):
    device = device_for(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    video = load_video(args.video)
    ef = predict_video(model, video, checkpoint["mean"], checkpoint["std"], args.n_clips, device, args.clip_batch_size)
    print(json.dumps({"video": str(args.video), "predicted_ef_percent": ef, "n_clips": args.n_clips}, indent=2))


def make_parser():
    parser = argparse.ArgumentParser(prog="echoef", description="EchoNet-Dynamic EF regression research pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train on TRAIN and select the best checkpoint on VAL")
    train_parser.add_argument("--filelist", type=Path, required=True)
    train_parser.add_argument("--video-dir", type=Path, required=True)
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=2)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--stat-samples", type=int, default=32)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--no-pretrained", action="store_true")
    train_parser.add_argument("--n-clips", type=int, default=5)
    train_parser.add_argument("--clip-batch-size", type=int, default=1)
    train_parser.add_argument("--device", default="auto")
    train_parser.set_defaults(func=train)

    eval_parser = commands.add_parser("evaluate", help="Evaluate a checkpoint on VAL or the held-out TEST split")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--filelist", type=Path, required=True)
    eval_parser.add_argument("--video-dir", type=Path, required=True)
    eval_parser.add_argument("--split", choices=["VAL", "TEST"], required=True)
    eval_parser.add_argument("--output", type=Path)
    eval_parser.add_argument("--n-clips", type=int, default=5)
    eval_parser.add_argument("--clip-batch-size", type=int, default=1)
    eval_parser.add_argument("--device", default="auto")
    eval_parser.set_defaults(func=evaluate)

    predict_parser = commands.add_parser("predict", help="Predict EF for a single AVI")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--video", type=Path, required=True)
    predict_parser.add_argument("--n-clips", type=int, default=5)
    predict_parser.add_argument("--clip-batch-size", type=int, default=1)
    predict_parser.add_argument("--device", default="auto")
    predict_parser.set_defaults(func=predict)
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if getattr(args, "n_clips", 1) < 1 or getattr(args, "clip_batch_size", 1) < 1:
        raise ValueError("n-clips and clip-batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
