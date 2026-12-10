# FDLP Audio Features and Classification

This repository contains two related projects:

1. **Standalone FDLP feature extractor ([`fdlp/`](fdlp/)):** A reusable Python implementation of Frequency Domain Linear Prediction (FDLP) for extracting sub-band temporal envelope representations from audio.
2. **Audio classification & acoustic robustness benchmarks ([`experiments/`](experiments/)):** Controlled Log-Mel, FDLP, and dual-branch Log-Mel + FDLP Gated Fusion sweeps on the ESC-50 environmental sound dataset and the RAVDESS emotional speech dataset across clean, additive-noise, and reverberant conditions.

## How FDLP works

Whereas conventional Time Domain Linear Prediction (TDLP) fits an all-pole autoregressive (AR) model to time-domain samples to approximate a signal's **power spectrum**, FDLP exploits time–frequency duality by applying linear prediction in the spectral domain:

1. **Full-segment DCT:** Computes the Discrete Cosine Transform (DCT) over a long analysis window rather than short STFT frames.
2. **Mel-weighted sub-band decomposition:** Splits the DCT coefficients into Mel-spaced frequency sub-bands (`nbands=36` by default, configurable via CLI/API).
3. **Temporal envelope estimation:** Fits an AR all-pole model within each sub-band (via regularized normal equations or least squares) to estimate the smooth **Hilbert envelope** (amplitude modulation contour) over time.
4. **Gain normalization & integration:** Normalizes sub-band envelope gain to suppress convolutive channel/reverberation scaling and integrates energy into short-time frames.

## Repository layout

```text
fdlp/                       Importable FDLP package (__init__.py, fdlp.py)
demos/                      Short-segment and full-clip FDLP notebooks
experiments/
  esc50/
    prepare_features.py     Build clean, noisy, reverb, and channel feature caches
    train_sweep.py          Run ESC-50 CNN/BiGRU/Fusion sweeps (clean & degraded)
    benchmark.ipynb         Detailed ESC-50 representation benchmark
  ravdess/
    prepare_features.py     Build clean, noisy, reverb, and channel feature caches
    train_sweep.py          Run RAVDESS CNN/BiGRU/Fusion sweeps (clean & degraded)
  summarise_benchmarks.py   Compare best logged Log-Mel and FDLP runs
tests/
  test_smoke.py             CPU-only package/import smoke tests
run_overnight_all.py        Resumable orchestrator for degraded robustness sweeps
smoke_test_noisy.py         End-to-end smoke test for noise mixing & noisy logging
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

`generate_env_feats` takes channel-first audio samples scaled to the customary 16-bit PCM range and returns sub-band envelope energies with shape `(nbands, frames)` (`(36, frames)` by default). Use `ar_solver="normal_eq"` (default, matching the classification experiments) or `ar_solver="lstsq"` (matching the interactive notebooks):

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
    nbands=36,
)
log_features = np.log(np.maximum(features, 1e-12))
```

For a five-second file, `extract_all(path, nbands=36)` loads and resamples the audio and returns the waveform, Log-Mel representation, and log-FDLP representation, with feature matrices of shape `(36, 500)` by default.

## FDLP demos

Open the notebooks in Jupyter:

- [`demos/FDLP_python.ipynb`](demos/FDLP_python.ipynb) compares FDLP and STFT Log-Mel spectrograms on a segment capped at four seconds.
- [`demos/FDLP_python_full_clip.ipynb`](demos/FDLP_python_full_clip.ipynb) compares and reconstructs the full audio clip.

Both notebooks use `ar_solver="lstsq"` to preserve the original notebook feature behavior. By default, they automatically generate an 8-second synthetic test clip (`demo_synthetic.wav`) if no custom audio file is specified; set `USER_AUDIO` in the audio setup cell to test with your own `.wav` file. Temporary feature arrays, manifests, and reconstructed audio are written to the ignored `Output_file/` directory.

## Dataset setup and feature preparation

Dataset audio, caches, and experiment outputs are not redistributed here. Place local downloads in the ignored `data/` directories below. Both feature-preparation scripts support parallel extraction (`--workers`), configurable sub-band counts (`--nbands`), deterministic additive noise (`--noise-type {clean,white,pink}` with `--snr-db` and `--seed`), synthetic Room Impulse Response reverberation (`--reverb-rt60`), telephone bandpass filtering (`--channel {clean,telephone}`), and sub-band envelope noise-floor subtraction (`--noise-comp {none,floor_sub}`).

### ESC-50

Download and extract ESC-50 so its metadata and audio are arranged as:

```text
experiments/esc50/data/ESC-50-master/
  audio/
  meta/esc50.csv
```

Generate clean or degraded feature caches:

```powershell
# Clean 36-band cache (default: experiments/esc50/cache/)
python experiments/esc50/prepare_features.py

# Degraded caches (10 dB white noise or RT60 = 0.6s reverberation)
python experiments/esc50/prepare_features.py --nbands 36 --noise-type white --snr-db 10 --cache-dir experiments/esc50/cache_b36_white_10dB
python experiments/esc50/prepare_features.py --nbands 36 --reverb-rt60 0.6 --cache-dir experiments/esc50/cache_b36_reverb_rt60_0.6s
```

You can override the dataset and cache locations with `--dataset-dir` and `--cache-dir`. The script saves raw waveforms, Log-Mel features, FDLP features, labels, official folds, and the ESC-10 mask.

### RAVDESS

Download the RAVDESS speech audio and extract the `.wav` files into:

```text
experiments/ravdess/data/raw_wavs/
```

The default configuration keeps speech modality `03`, maps the eight emotion labels, standardizes clips to 3.5 seconds (`350` frames), and assigns actors to five speaker-disjoint folds. Generate clean or degraded feature caches with:

```powershell
# Clean 36-band cache (default: experiments/ravdess/cache/)
python experiments/ravdess/prepare_features.py

# Degraded caches (10 dB white noise or RT60 = 0.6s reverberation)
python experiments/ravdess/prepare_features.py --nbands 36 --noise-type white --snr-db 10 --cache-dir experiments/ravdess/cache_b36_white_10dB
python experiments/ravdess/prepare_features.py --nbands 36 --reverb-rt60 0.6 --cache-dir experiments/ravdess/cache_b36_reverb_rt60_0.6s
```

Use `--audio-dir` and `--cache-dir` to override the paths, or add `--include-non-speech` to include song clips.

## Training, robustness sweeps, and results

Both `train_sweep.py` modules support single-stream 2D CNN (`arch="cnn2d"`), Bidirectional GRU (`arch="bigru"`), and dual-branch Log-Mel + FDLP Fusion (`mode="fusion"`, supporting `fusion_type="gated"` and `"concat"`) across `clean`, `clean_train_noisy_test` (mismatched), and `noisy_train_test` regimes:

```powershell
# Clean parameter sweeps
python experiments/esc50/train_sweep.py
python experiments/ravdess/train_sweep.py
python experiments/summarise_benchmarks.py

# Resumable degraded robustness sweep (10 dB white noise & RT60 = 0.6s reverberation)
python run_overnight_all.py
```

### Clean benchmark results (5-fold cross-validation)

| Dataset | Log-Mel | FDLP | Difference (Mel − FDLP) |
| :--- | :---: | :---: | :---: |
| ESC-50 (50 classes) | 74.05% ± 2.51% | 69.70% ± 3.08% | +4.35 percentage points |
| RAVDESS (8 emotions) | 69.57% ± 3.68% | 66.60% ± 3.50% | +2.97 percentage points |

### Mismatched robustness results (`Clean-Train` → `Degraded-Test`, `nbands=36`)

All degraded evaluations below train a 4-block 2D CNN (`64-128-256-512`, `avg+max` pooling) strictly on clean audio and evaluate on unseen degraded validation folds:

| Dataset | Condition | Representation | Mean Acc (± Std) | Delta vs. Clean | Macro F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **ESC-50** | `white_10dB` (10 dB white noise) | Log-Mel | 47.45% ± 1.57% | -35.95 pp | 45.76% |
| **ESC-50** | `white_10dB` (10 dB white noise) | FDLP | 38.50% ± 2.02% | -33.35 pp | 36.62% |
| **ESC-50** | `white_10dB` (10 dB white noise) | Gated Fusion | 47.00% ± 2.30% | — | 44.12% |
| **ESC-50** | `white_10dB_comp` (`floor_sub` + `per_band`) | FDLP | 32.30% ± 1.13% | -39.55 pp | 29.90% |
| **ESC-50** | `reverb_rt60_0.6s` (0.6s room echo) | Log-Mel | 63.20% ± 3.99% | -20.20 pp | 60.09% |
| **ESC-50** | `reverb_rt60_0.6s` (0.6s room echo) | FDLP | 42.90% ± 2.32% | -28.95 pp | 39.70% |
| **ESC-50** | `reverb_rt60_0.6s` (0.6s room echo) | Gated Fusion | 62.50% ± 2.47% | — | 59.39% |
| **RAVDESS** | `white_10dB` (10 dB white noise) | Log-Mel | 38.43% ± 3.13% | -31.13 pp | 26.66% |
| **RAVDESS** | `white_10dB` (10 dB white noise) | FDLP | 29.08% ± 3.43% | -37.50 pp | 19.70% |
| **RAVDESS** | `white_10dB` (10 dB white noise) | Gated Fusion | 36.98% ± 1.78% | — | **28.44%** |
| **RAVDESS** | `white_10dB_comp` (`floor_sub` + `per_band`) | FDLP | 25.85% ± 3.02% | -40.73 pp | 15.53% |
| **RAVDESS** | `reverb_rt60_0.6s` (0.6s room echo) | Log-Mel | 49.53% ± 3.33% | -20.04 pp | 44.22% |
| **RAVDESS** | `reverb_rt60_0.6s` (0.6s room echo) | FDLP | 40.54% ± 3.93% | -26.04 pp | 35.05% |
| **RAVDESS** | `reverb_rt60_0.6s` (0.6s room echo) | Gated Fusion | 48.73% ± 5.09% | — | 43.90% |

**Key empirical takeaways:**

- Under clean-trained 2D-CNN domain shift without modulation-spectrum front-ends, raw log-FDLP envelopes trail Log-Mel across both additive white noise and `0.6s` reverberation, as room decay tails smear raw 10 ms temporal envelope edges and RAVDESS emotion relies heavily on pitch harmonics discarded in the FM residual.
- **Gated Fusion** recovers nearly all of Log-Mel's accuracy across degraded conditions (`47.00%` vs. `47.45%` noisy ESC-50; `62.50%` vs. `63.20%` reverberant ESC-50) and achieves the highest RAVDESS noisy Macro F1 (`28.44%` vs. `26.66%`) with nearly half the fold-to-fold standard deviation (`±1.78%` vs. `±3.13%`).

## Tests

Run the CPU package smoke test and the end-to-end noisy pipeline smoke test:

```powershell
pytest
python smoke_test_noisy.py
```

## Attribution and licenses

This codebase is licensed under the [GNU General Public License v3](LICENSE). The FDLP implementation is based on Sriram Ganapathy, *Signal Analysis Using Autoregressive Models of Amplitude Modulation*, PhD dissertation, Johns Hopkins University, 2012.

The datasets are separate third-party works and their audio is not included:

- **ESC-50:** Full dataset licensed under CC BY-NC 3.0; ESC-10 subset under CC BY 3.0. Cite: K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” *Proceedings of the 23rd Annual ACM Conference on Multimedia*, 2015, [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390). See the [official ESC-50 repository](https://github.com/karoldvl/ESC-50) for download and licensing details.
- **RAVDESS:** Licensed under CC BY-NC-SA 4.0. Cite: S. R. Livingstone and F. A. Russo, “The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English,” *PLOS ONE*, 13(5), e0196391, 2018, [doi:10.1371/journal.pone.0196391](https://doi.org/10.1371/journal.pone.0196391). See the [RAVDESS dataset page](https://smartlaboratory.org/resources/speech-song-database-ravdess/) and [Zenodo record](https://zenodo.org/records/1188976) for terms and access instructions.

Do not redistribute either dataset's audio with this repository. Obtain the datasets from their respective providers and comply with their terms.