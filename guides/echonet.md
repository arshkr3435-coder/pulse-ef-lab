# EchoNet-Dynamic experiment

This optional pipeline estimates left ventricular ejection fraction (EF) from EchoNet-Dynamic AVI videos. It trains an R(2+1)D-18 video CNN with Kinetics-400 weights, uses the official `FileList.csv` split, and averages predictions from several clips per video. You need to supply EchoNet-Dynamic data and train a checkpoint for this pipeline. The [browser demo](../README.md) uses the separate CAMUS model.

## Requirements

- Python 3.10 or later
- An NVIDIA GPU with a CUDA-enabled PyTorch installation for practical training
- Access to EchoNet-Dynamic `FileList.csv` and its `Videos/` directory (see the [dataset page](https://echonet.github.io/dynamic/))

The [upstream GitHub repository](https://github.com/echonet/dynamic) contains source code and a [released EF checkpoint](https://github.com/echonet/dynamic/releases/tag/v1.0.0). It does not contain the 10,030 training videos. The dataset page directs users to the Stanford AIMI shared datasets portal and sets out a personal, non-commercial research use agreement. The upstream checkpoint is already trained by the authors, but it uses their checkpoint format and preprocessing; this app's `predict` command expects a checkpoint produced by this app's `train` command.

Install a matching CUDA build of PyTorch and torchvision using the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install this project:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Install the CUDA builds of torch and torchvision first, per the PyTorch installer.
python -m pip install -e .
```

Torchvision downloads the pretrained weights on the first training run. Use `--no-pretrained` for a quick pipeline check with random initialization. The dependencies and dataset can be large. Stanford manages access to the EchoNet dataset.

## Dataset layout

```text
EchoNet-Dynamic/
  FileList.csv
  Videos/
    <FileName>.avi
```

The code accepts `FileName` values with or without the `.avi` suffix. It verifies split names, unique file names, and EF values in the 0–100 percentage range. The `TRAIN` split supplies training clips, channel statistics, and the mean-EF baseline; `VAL` selects the checkpoint. Training skips `TEST` labels and videos. The `TEST` videos are decoded only when `evaluate --split TEST` is explicitly run.

## Train

```powershell
echoef train --filelist C:\data\EchoNet-Dynamic\FileList.csv --video-dir C:\data\EchoNet-Dynamic\Videos --output-dir runs\first
```

Defaults are 20 epochs, batch size 2, 32 training videos for channel statistics, and five validation clips per video. Training samples a random 32-frame clip at period 2 on each access. Videos shorter than the 63-frame span are zero padded after normalization, matching the upstream code's mean-color padding. OpenCV decodes to RGB float32 in `[0,1]`; training-only per-channel mean and standard deviation are saved with the checkpoint. The full training video is decoded per access, so training may be I/O bound. `runs/first/best.pt` stores the checkpoint with the lowest validation MAE, while `history.csv`, `run.json`, and `summary.json` record the run.

For a slow CPU pipeline check, pass `--device cpu`. It is not practical for the full dataset. If pretrained weights have already been cached, training can run without network access.

## Evaluate

```powershell
echoef evaluate --checkpoint runs\first\best.pt --filelist C:\data\EchoNet-Dynamic\FileList.csv --video-dir C:\data\EchoNet-Dynamic\Videos --split VAL
echoef evaluate --checkpoint runs\first\best.pt --filelist C:\data\EchoNet-Dynamic\FileList.csv --video-dir C:\data\EchoNet-Dynamic\Videos --split TEST
```

Run `TEST` only after training choices are final. Evaluation writes one row per video with true EF, predicted EF, absolute error, and the training mean baseline. Its JSON report gives model and baseline MAE in EF percentage points. The [upstream EF code](https://github.com/echonet/dynamic/blob/master/echonet/utils/video.py) evaluates all possible clip starts. This implementation uses a configurable number of evenly spaced clips (default five), which changes the evaluation protocol.

## Predict one video

```powershell
echoef predict --checkpoint runs\first\best.pt --video C:\data\example.avi
```

`--n-clips` and `--clip-batch-size` control inference sampling and memory use. The default clip batch size is one. Set `--device cpu` for CPU inference.
