"""Dataset, video preprocessing, model, and evaluation primitives."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CLIP_LENGTH = 32
CLIP_PERIOD = 2
CLIP_SPAN = (CLIP_LENGTH - 1) * CLIP_PERIOD + 1
IMAGE_SIZE = 112
SPLITS = {"TRAIN", "VAL", "TEST"}


@dataclass(frozen=True)
class Record:
    filename: str
    ef: float
    split: str


def read_filelist(path: Path, *, skip_test: bool = False) -> list[Record]:
    """Read official splits; training can leave TEST labels unread."""
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        needed = {"FileName", "EF", "Split"}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            raise ValueError(f"FileList.csv must contain {', '.join(sorted(needed))}")
        rows: list[Record] = []
        seen: set[str] = set()
        for line, row in enumerate(reader, start=2):
            filename = (row["FileName"] or "").strip()
            split = (row["Split"] or "").strip().upper()
            name = Path(filename)
            if not filename or name.name != filename or "/" in filename or "\\" in filename or any(char in filename for char in '<>:"|?*') or filename in {".", ".."}:
                raise ValueError(f"Unsafe FileName on line {line}: {filename!r}")
            if not filename.lower().endswith(".avi"):
                filename += ".avi"
            key = filename.casefold()
            if key in seen:
                raise ValueError(f"Duplicate video in FileList.csv: {filename}")
            seen.add(key)
            if split not in SPLITS:
                raise ValueError(f"Invalid Split on line {line}: {split!r}")
            if skip_test and split == "TEST":
                continue
            try:
                ef = float(row["EF"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid EF on line {line}") from exc
            if not math.isfinite(ef) or not 0 <= ef <= 100:
                raise ValueError(f"EF must be a percentage from 0 to 100 on line {line}")
            rows.append(Record(filename, ef, split))
    if not rows:
        raise ValueError("FileList.csv is empty")
    if max(record.ef for record in rows) <= 1:
        raise ValueError("EF values appear to be fractions; expected percentages such as 69.4")
    return rows


def select_split(records: Iterable[Record], split: str) -> list[Record]:
    selected = [record for record in records if record.split == split]
    if not selected:
        raise ValueError(f"No {split} rows in FileList.csv")
    return selected


def video_path(video_dir: Path, filename: str) -> Path:
    path = video_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Video missing: {path}")
    return path


def load_video(path: Path):
    """Decode an AVI to float32 RGB in [0,1], shaped (C,T,112,112)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
                frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Video has no decodable frames: {path}")
    return np.stack(frames, axis=0).transpose(3, 0, 1, 2).astype(np.float32) / 255.0


def clip_starts(frame_count: int, n_clips: int) -> list[int]:
    """Evenly spaced valid starts, with zero as the only short-video start."""
    if frame_count < 1 or n_clips < 1:
        raise ValueError("frame_count and n_clips must be positive")
    maximum = max(frame_count - CLIP_SPAN, 0)
    if n_clips == 1:
        return [maximum // 2]
    return [round(i * maximum / (n_clips - 1)) for i in range(n_clips)]


def sample_clip(video, start: int):
    """Take 32 frames at period 2; append zero frames when needed."""
    import numpy as np

    if video.ndim != 4 or video.shape[0] != 3 or video.shape[1] < 1:
        raise ValueError("Expected a nonempty (3,T,H,W) video")
    if start < 0 or start > max(video.shape[1] - CLIP_SPAN, 0):
        raise ValueError("Clip start is outside the valid range")
    indices = start + CLIP_PERIOD * np.arange(CLIP_LENGTH)
    clip = np.zeros((3, CLIP_LENGTH, video.shape[2], video.shape[3]), dtype=np.float32)
    valid = indices < video.shape[1]
    clip[:, valid] = video[:, indices[valid]]
    return clip


def normalize(clip, mean, std):
    import numpy as np

    return (clip - np.asarray(mean, dtype=np.float32).reshape(3, 1, 1, 1)) / np.asarray(std, dtype=np.float32).reshape(3, 1, 1, 1)


def compute_stats(records: list[Record], video_dir: Path, sample_size: int, seed: int) -> tuple[list[float], list[float]]:
    """Estimate channel moments from TRAIN pixels only, before padding."""
    import numpy as np

    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    chosen = random.Random(seed).sample(records, min(sample_size, len(records)))
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    count = 0
    for record in chosen:
        video = load_video(video_path(video_dir, record.filename))
        total += video.sum(axis=(1, 2, 3), dtype=np.float64)
        squares += np.square(video, dtype=np.float64).sum(axis=(1, 2, 3))
        count += video.shape[1] * video.shape[2] * video.shape[3]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-12))
    return mean.tolist(), std.tolist()


def make_model(pretrained: bool):
    import torch
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


def predict_video(model, video, mean, std, n_clips: int, device, clip_batch_size: int = 1) -> float:
    import numpy as np
    import torch

    if clip_batch_size < 1:
        raise ValueError("clip_batch_size must be positive")
    starts = clip_starts(video.shape[1], n_clips)
    video = normalize(video, mean, std)
    predictions = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(starts), clip_batch_size):
            clips = np.stack([sample_clip(video, start) for start in starts[offset:offset + clip_batch_size]])
            tensor = torch.from_numpy(clips).to(device)
            predictions.extend(model(tensor).flatten().cpu().tolist())
    return float(sum(predictions) / len(predictions))


def mean_baseline(train_records: list[Record]) -> float:
    return sum(row.ef for row in train_records) / len(train_records)


def mae(predictions: Iterable[float], targets: Iterable[float]) -> float:
    pairs = list(zip(predictions, targets, strict=True))
    if not pairs:
        raise ValueError("MAE needs at least one prediction")
    return sum(abs(pred - target) for pred, target in pairs) / len(pairs)
