# AnoPP-EDPO: Early Detection of False Data Injection Attacks

This repository contains the code, dataset placeholders, configuration files, and lightweight result summaries used for the paper:

> Early Detection of False Data Injection Attacks in Industrial Sensor Networks

The implementation couples an Anomaly Perception Policy (AnoPP) with an Early Detection Policy Optimization (EDPO) detector for early warning in multivariate sensor streams.

## Repository Layout

```text
.
|-- datasets/              # Placeholders for processed MSL, SMAP, SMD, SWaT, and WADI arrays
|-- detectors/             # Threshold, RL-baseline, and EDPO detectors
|-- layers/                # Transformer/forecasting model layers
|-- signals/               # Dataset, dataloader, and EDPO environment code
|-- time_series_models/    # AnoPP and perception baselines
|-- utils/                 # Shared utilities
|-- exp/                   # Lightweight configs and text/CSV summaries
|-- pretraining.py         # Train/evaluate perception models
|-- detect.py              # Train/evaluate detectors
`-- metrics.py             # AUC/AP, PA metrics, FAR/FNR/ADR helpers
```

Large generated artifacts such as checkpoints, cached anomaly scores, uploaded bundles, and intermediate experiment folders are intentionally excluded. Running the training scripts will regenerate checkpoints and result files under `exp/`.

## Data

The processed benchmark arrays are not redistributed in this public repository to avoid potential dataset-license restrictions. Instead, `datasets/` contains placeholders with the expected filenames and paths:

- MSL
- SMAP
- SMD
- SWaT
- WADI

After obtaining the corresponding benchmark datasets from their official sources, regenerate or place the processed arrays at the paths indicated by:

- `label.npy.placeholder`
- `test.npy.placeholder`
- `train.npy.placeholder`

Local `.npy` files under `datasets/` are ignored by Git. If you intentionally publish a derived dataset package separately, use Git LFS or an archival service such as Zenodo, because several arrays exceed normal GitHub file-size limits.

Before making any dataset package public, verify the redistribution terms for each benchmark dataset, especially access-controlled industrial testbed datasets such as SWaT and WADI.

## Environment

Python 3.12 is recommended.

Using `uv`:

```bash
uv sync
```

Using `pip`:

```bash
python -m venv .venv
pip install -r requirements.txt
```

The original experiments used PyTorch/TorchRL/TensorDict. GPU execution is recommended for EDPO and RL-baseline training.

## Basic Usage

Train or evaluate a perception model:

```bash
python pretraining.py --configs exp/pretraining/AnomalyPerceptionPolicy/WADI
```

Train or evaluate a detector:

```bash
python detect.py --configs exp/detect/AnomalyPerceptionPolicy/EADPODetector/WADI
```

The lightweight `exp/` tree contains `config.toml`, `results.txt`, PR-curve figures, and summary CSV/JSON files. Model checkpoints are not included in this release package to keep the repository manageable; they can be regenerated from the included configs after the datasets are prepared locally.

## Notes on Reproducibility

The paper reports both point-adjusted detection metrics and event-level first-alarm metrics. The latter should be interpreted together with event detection rate because MTTD is averaged only over detected events.

## License

This repository is released under the MIT License. If your institution or data providers require a different license, update `LICENSE` before publishing the repository.
