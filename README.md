# FDLP Audio Features and Classification

This repository contains two related projects:

1. **Standalone FDLP feature extractor ([`fdlp/`](fdlp/)):** A reusable Python implementation of Frequency Domain Linear Prediction (FDLP) for extracting sub-band temporal envelope representations from audio.
2. **Audio classification benchmarks ([`experiments/`](experiments/)):** Controlled Log-Mel versus FDLP CNN classification sweeps on the ESC-50 environmental sound dataset and the RAVDESS emotional speech dataset.

## How FDLP works

Whereas conventional Time Domain Linear Prediction (TDLP) fits an all-pole autoregressive (AR) model to time-domain samples to approximate a signal's **power spectrum**, FDLP exploits time–frequency duality by applying linear prediction in the spectral domain:

1. **Full-segment DCT:** Computes the Discrete Cosine Transform (DCT) over a long analysis window rather than short STFT frames.
2. **Mel-weighted sub-band decomposition:** Splits the DCT coefficients into 36 Mel-spaced frequency sub-bands.
3. **Temporal envelope estimation:** Fits an AR all-pole model within each sub-band (via regularized normal equations or least squares) to estimate the smooth **Hilbert envelope** (amplitude modulation contour) over time.
4. **Gain normalization & integration:** Normalizes sub-band envelope gain to suppress convolutive channel/reverberation effects and integrates energy into short-time frames.

## Repository layout

```text
fdlp/                       Importable FDLP package (__init__.py, fdlp.py)
demos/                      Short-segment and full-clip FDLP notebooks
experiments/
  esc50/
    prepare_features.py     Build raw, Log-Mel, and FDLP caches
    train_sweep.py          Run ESC-50 CNN sweeps
    benchmark.ipynb         Detailed ESC-50 representation benchmark
  ravdess/
    prepare_features.py     Build Log-Mel and FDLP caches
    train_sweep.py          Run RAVDESS CNN sweeps
  summarise_benchmarks.py   Compare best logged Log-Mel and FDLP runs
tests/
  test_smoke.py             CPU-only package/import smoke tests
```

## Setup

Use Python 3.10 or later. From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install Jupyter (`python -m pip install jupyter`) if you want to run the demo notebooks. For GPU training, install the PyTorch build matching your CUDA driver using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The feature extractors and smoke tests run on CPU; the classification sweeps require CUDA and report a clear error if CUDA is unavailable.

## FDLP API quickstart

`generate_env_feats` takes channel-first audio samples scaled to the customary 16-bit PCM range and returns sub-band envelope energies with shape `(36, frames)`. Use `ar_solver="normal_eq"` (default, matching the classification experiments) or `ar_solver="lstsq"` (matching the interactive notebooks):

```python
import numpy as np
from fdlp import generate_env_feats

sample_rate = 16000
time = np.arange(sample_rate, dtype=np.float64) / sample_rate
waveform = np.sin(2 * np.pi * 440 * time)
features = generate_env_feats(
    (waveform[np.newaxis, :] * (2**15)).astype(np.float64),
    sr=sample_rate,
    ar_solver="normal_eq",
)
log_features = np.log(np.maximum(features, 1e-12))
```

For a five-second file, `extract_all(path)` loads and resamples the audio and returns the waveform, Log-Mel representation, and log-FDLP representation, with feature matrices of shape `(36, 500)` by default.

## FDLP demos

Open the notebooks in Jupyter:

- [`demos/FDLP_python.ipynb`](demos/FDLP_python.ipynb) compares FDLP and STFT Log-Mel spectrograms on a segment capped at four seconds.
- [`demos/FDLP_python_full_clip.ipynb`](demos/FDLP_python_full_clip.ipynb) compares and reconstructs the full audio clip.

Both notebooks use `ar_solver="lstsq"` to preserve the original notebook feature behavior. By default, they automatically generate an 8-second synthetic test clip (`demo_synthetic.wav`) if no custom audio file is specified; set `USER_AUDIO` in the audio setup cell to test with your own `.wav` file. Temporary feature arrays, manifests, and reconstructed audio are written to the ignored `Output_file/` directory.

## Dataset setup and feature preparation

Dataset audio, caches, and experiment outputs are not redistributed here. Place local downloads in the ignored `data/` directories below.

### ESC-50

Download and extract ESC-50 so its metadata and audio are arranged as:

```text
experiments/esc50/data/ESC-50-master/
  audio/
  meta/esc50.csv
```

Generate the feature caches:

```powershell
python experiments/esc50/prepare_features.py
```

You can override the dataset and cache locations with `--dataset-dir` and `--cache-dir`. The script saves raw waveforms, Log-Mel features, FDLP features, labels, official folds, and the ESC-10 mask under `experiments/esc50/cache/`.

### RAVDESS

Download the RAVDESS speech audio and extract the `.wav` files into:

```text
experiments/ravdess/data/raw_wavs/
```

The default configuration keeps speech modality `03`, maps the eight emotion labels, and assigns actors to five speaker-disjoint folds. Generate the feature caches with:

```powershell
python experiments/ravdess/prepare_features.py
```

Use `--audio-dir` and `--cache-dir` to override the paths, or add `--include-non-speech` to include song clips. Caches are written to `experiments/ravdess/cache/`.

## Training and results

Both training sweeps preserve the existing CNN architectures, sweep configurations, optimizer settings, and 5-fold cross-validation splits. They require a CUDA-enabled PyTorch install and write logs under each experiment's ignored `results/` directory:

```powershell
python experiments/esc50/train_sweep.py
python experiments/ravdess/train_sweep.py
python experiments/summarise_benchmarks.py
```

The RAVDESS sweep requires its `y.npy` and `folds.npy` cache files and raises a clear error pointing to `experiments/ravdess/prepare_features.py` if they are missing.

Best benchmark results across the 5 cross-validation folds (mean accuracy ± standard deviation):

| Dataset | Log-Mel | FDLP | Difference (Mel − FDLP) |
| :--- | :---: | :---: | :---: |
| ESC-50 (50 classes) | 74.05% ± 2.51% | 69.70% ± 3.08% | +4.35 percentage points |
| RAVDESS (8 emotions) | 69.57% ± 3.68% | 66.60% ± 3.50% | +2.97 percentage points |

## Tests

The smoke test uses synthetic audio and runs on CPU:

```powershell
pytest
```

## Attribution and licenses

This codebase is licensed under the [GNU General Public License v3](LICENSE). The FDLP implementation is based on Sriram Ganapathy, *Signal Analysis Using Autoregressive Models of Amplitude Modulation*, PhD dissertation, Johns Hopkins University, 2012.

The datasets are separate third-party works and their audio is not included:

- **ESC-50:** Full dataset licensed under CC BY-NC 3.0; ESC-10 subset under CC BY 3.0. Cite: K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” *Proceedings of the 23rd Annual ACM Conference on Multimedia*, 2015, [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390). See the [official ESC-50 repository](https://github.com/karoldvl/ESC-50) for download and licensing details.
- **RAVDESS:** Licensed under CC BY-NC-SA 4.0. Cite: S. R. Livingstone and F. A. Russo, “The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English,” *PLOS ONE*, 13(5), e0196391, 2018, [doi:10.1371/journal.pone.0196391](https://doi.org/10.1371/journal.pone.0196391). See the [RAVDESS dataset page](https://smartlaboratory.org/resources/speech-song-database-ravdess/) and [Zenodo record](https://zenodo.org/records/1188976) for terms and access instructions.

Do not redistribute either dataset's audio with this repository. Obtain the datasets from their respective providers and comply with their terms.