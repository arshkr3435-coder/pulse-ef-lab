<img src="docs/assets/anatomical-heart.webp" alt="Illustration of a human heart" align="right" width="145">

# Pulse EF Lab

[Open the live demo](https://arshkr3435-coder.github.io/pulse-ef-lab/) · [Training code](src/echoef/camus_cpu.py) · [Test results](reports/test_report.json)

Pulse EF Lab estimates left ventricular ejection fraction (EF) from a short four-chamber ultrasound video. The browser downloads a compact 3D convolutional network trained on 400 CAMUS patients. Video decoding and inference run on your device. The app does not upload or store your clip.

**For non-commercial scientific research only.** The model has only been tested on CAMUS. Do not use its estimates for diagnosis or patient care.

## Try the demo

Select **Try sample video** in the [analysis panel](https://arshkr3435-coder.github.io/pulse-ef-lab/#analyze) to load a bundled CAMUS clip and automatically run the model. The reference EF is 40%. [Sample attribution and modifications](docs/samples/README.md) are included.

1. Open [Analyze a video](https://arshkr3435-coder.github.io/pulse-ef-lab/#analyze) and select a four-chamber clip from end diastole to end systole. Use a browser-compatible MP4 or WebM up to 100 MB.
2. Check the preview and wait for **Model ready**.
3. Select **Run analysis** to see the estimated EF as a percentage.

The app samples 16 frames, resizes them to 64 × 64 grayscale, and applies the [training normalization](docs/model/model.json). ONNX Runtime Web evaluates the [exported model](docs/model/camus_cpu.onnx) using WebAssembly. The anatomical illustration is separate from the video analysis.

## Results on CAMUS

The validation set selected epoch 3 of a CPU training run with seed 42. Each patient appears in only one split. Mean absolute error (MAE) is measured in EF percentage points. The baseline predicts the mean EF of the training set for every patient.

| Split | Patients | Model MAE | Baseline MAE |
| --- | ---: | ---: | ---: |
| [Validation](reports/training_report.json) | 50 | 9.81 | 10.06 |
| [Test](reports/test_report.json) | 50 | 8.80 | 9.36 |

The test MAE difference was 0.57 points in favor of the model, calculated before rounding. The 95% bootstrap interval for baseline MAE minus model MAE was −0.32 to 1.48 points. It includes zero, so the improvement remains uncertain. These scores describe the original test sequences. Browser decoding and video compression can affect estimates.

## Run the website locally

The [docs](docs/) folder contains the full GitHub Pages site, including model weights, JavaScript and WebAssembly. To serve it from the repository root, run

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost on port 8000](http://127.0.0.1:8000/). The demo requires no Python packages or GPU. GitHub Pages publishes `/docs` on the `main` branch.

## Reproduce the CAMUS experiment

Use Python 3.10 or later in a virtual environment. Install a CPU build of PyTorch suitable for your platform and then install the project with the CAMUS and ONNX dependencies.

```sh
python -m pip install -e ".[camus,export]"
python scripts/download_camus.py
python -m echoef.camus_cpu train
```

Once model selection is complete, evaluate the held-out set and export the checkpoint. The export checks ONNX against PyTorch on a cached validation sequence.

```sh
python scripts/download_camus.py --include-test
python -m echoef.camus_cpu evaluate
python scripts/export_camus_onnx.py --output-dir runs/camus_cpu/onnx
```

These commands write datasets and caches under `data/` and local training artifacts under `runs/`. The repository includes the inference model, aggregate results and one licensed, resized demonstration clip. Raw scans, training checkpoints with patient identifiers and individual predictions stay out of Git.

To predict with your locally trained checkpoint or run the unit tests, use

```sh
python -m echoef.camus_cpu predict --video example.avi
python -m unittest discover -s tests -v
```

The [EchoNet-Dynamic guide](guides/echonet.md) covers the optional R(2+1)D-18 training pipeline for a separate dataset.

## Data and credits

- **CAMUS** by S. Leclerc et al., [Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography](https://doi.org/10.1109/TMI.2019.2900516), IEEE Transactions on Medical Imaging, 38(9), 2198–2210, 2019. [Original project](https://www.creatis.insa-lyon.fr/Challenge/camus/).
- Training used the four-chamber view from the [MedOtter half-sequence conversion](https://huggingface.co/datasets/MedOtter/CAMUS/tree/6120b33470ab6af797c82922ab1f7e2262a36815/half_sequence). The [dataset terms](https://huggingface.co/datasets/MedOtter/CAMUS#license) specify non-commercial scientific research, attribution and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The downloaded data is sampled and resized for training.
- The demo bundles [ONNX Runtime Web](docs/vendor/ORT-LICENSE.txt) and [Three.js](docs/vendor/THREE-LICENSE.txt). The anatomical hero artwork was generated for this project.
