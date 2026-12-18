"""Export the trained compact CAMUS model for browser inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from echoef.camus_cpu import as_tensor, make_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/camus_cpu/best_camus_cpu.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/model"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "camus_cpu_v1":
        raise ValueError("Expected a CAMUS CPU checkpoint")
    model = make_model().eval()
    model.load_state_dict(checkpoint["state_dict"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "camus_cpu.onnx"
    sample = torch.zeros((1, 1, 16, 64, 64), dtype=torch.float32)
    torch.onnx.export(model, sample, output, input_names=["video"], output_names=["scaled_ef"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(output))

    # Compare numerical outputs on a real cached validation sequence.
    with np.load("data/camus/cache/camus_4ch_validation.npz") as data:
        actual = as_tensor(data["videos"][:1], checkpoint["pixel_mean"], checkpoint["pixel_std"])
    with torch.inference_mode():
        expected = model(actual).numpy()
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    observed = session.run(None, {"video": actual.numpy()})[0]
    max_difference = float(np.max(np.abs(expected - observed)))
    if max_difference > 1e-4:
        raise AssertionError(f"ONNX differs from PyTorch by {max_difference}")

    metadata = {
        "format": "camus_cpu_v1",
        "input_shape": [1, 1, 16, 64, 64],
        "input_name": "video",
        "output_name": "scaled_ef",
        "pixel_mean": checkpoint["pixel_mean"],
        "pixel_std": checkpoint["pixel_std"],
        "target_mean": checkpoint["target_mean"],
        "target_std": checkpoint["target_std"],
        "test_mae_pp": 8.797447204589844,
        "baseline_test_mae_pp": 9.364399909973145,
        "test_patients": 50,
        "onnx_max_abs_diff": max_difference,
        "dataset": "CAMUS 4CH ED-to-ES half-sequences",
        "intended_use": "Research demonstration only. Not for diagnosis or patient care.",
    }
    (args.output_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"onnx": str(output), "bytes": output.stat().st_size, "max_abs_diff": max_difference}, indent=2))


if __name__ == "__main__":
    main()
