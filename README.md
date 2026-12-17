# FDLP Audio Features and Classification

Reusable **Frequency Domain Linear Prediction (FDLP)** feature extractor ([`fdlp/`](fdlp/)) and controlled **Log-Mel vs. FDLP vs. Gated Fusion** classification & robustness benchmarks ([`experiments/`](experiments/)) across **ESC-50**, **RAVDESS**, and **UrbanSound8K**.

## Overview

Whereas conventional Time Domain Linear Prediction (TDLP) fits an all-pole autoregressive (AR) model to time-domain samples to approximate a **power spectrum**, FDLP exploits time–frequency duality by applying linear prediction in the spectral domain:

1. **Full-segment DCT** over a long analysis window rather than short STFT frames.
2. **Mel-weighted sub-band decomposition** (`nbands=36` by default, configurable).
3. **AR temporal envelope estimation** per sub-band to recover the smooth Hilbert amplitude modulation contour.
4. **Gain normalization & short-time integration** to suppress convolutive channel/reverberation scaling.

### Repository Layout

```text
fdlp/                       Importable FDLP package (__init__.py, fdlp.py)
demos/                      Short-segment and full-clip FDLP Jupyter notebooks
configs/
  example_sweep.json        Example JSON config for run_classification.py
experiments/
  esc50/
    prepare_features.py     Clean, noisy, reverb, and channel cache builder
    train_sweep.py          5-fold official CV runner (CNN, BiGRU, Fusion)
    benchmark.ipynb         Detailed ESC-50 representation benchmark
  ravdess/
    prepare_features.py     Clean, noisy, reverb, and channel cache builder
    train_sweep.py          5-fold speaker-disjoint CV runner (CNN, BiGRU, Fusion)
  urbansound8k/
    prepare_features.py     Clean, noisy, reverb, and channel cache builder
    train_sweep.py          10-fold official CV runner (CNN, BiGRU, Fusion)
  summarise_benchmarks.py   Compare best logged ESC-50 and RAVDESS runs
tests/
  test_smoke.py             CPU-only package/import smoke tests
run_classification.py       Unified CLI and JSON-config orchestrator
```

---

## Step-by-Step Setup

### 1. Clone & Create Virtual Environment

Requires **Python 3.10+** and a **CUDA-capable GPU** for training (feature extraction and `pytest` run on CPU):

```powershell
git clone https://github.com/Fardeen-hayath/Audio-processing-FDLP-representation.git FDLP_clean
cd FDLP_clean

py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify PyTorch sees your GPU (if `False`, install the matching CUDA build from the [PyTorch installation selector](https://pytorch.org/get-started/locally/)):

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 2. Verify Installation

```powershell
pytest
```

### 3. Download & Place Datasets

Audio datasets, extracted `.npy` caches, and `results/` logs are ignored by Git. Place your local downloads in the exact folders below:

```text
# ESC-50 (50 classes, 5 official folds)
experiments/esc50/data/ESC-50-master/
  audio/
  meta/esc50.csv

# RAVDESS (8 emotions, speech modality 03, 5 speaker-disjoint folds)
experiments/ravdess/data/raw_wavs/
  *.wav

# UrbanSound8K (10 classes, 10 official folds)
experiments/urbansound8k/data/UrbanSound8K/
  audio/
    fold1/ ... fold10/
  metadata/UrbanSound8K.csv
```

### 4. Extract Feature Caches (Optional Pre-Step)

`run_classification.py` extracts missing caches automatically, or you can pre-build them manually:

```powershell
# Clean 36-band caches
python experiments/esc50/prepare_features.py --nbands 36 --cache-dir experiments/esc50/cache_b36
python experiments/ravdess/prepare_features.py --nbands 36 --cache-dir experiments/ravdess/cache_b36
python experiments/urbansound8k/prepare_features.py --nbands 36 --cache-dir experiments/urbansound8k/cache_b36

# Degraded caches (examples: 10 dB white noise or RT60 = 0.6s reverberation)
python experiments/esc50/prepare_features.py --nbands 36 --noise-type white --snr-db 10 --cache-dir experiments/esc50/cache_b36_white_10dB
python experiments/ravdess/prepare_features.py --nbands 36 --reverb-rt60 0.6 --cache-dir experiments/ravdess/cache_b36_reverb_rt60_0.6s
python experiments/urbansound8k/prepare_features.py --nbands 36 --noise-type white --snr-db 10 --cache-dir experiments/urbansound8k/cache_b36_white_10dB
```

### 5. Preview & Run Your First Sweep

Always preview with `--dry-run` before launching a long job:

```powershell
python run_classification.py --config configs/example_sweep.json --dry-run
python run_classification.py --config configs/example_sweep.json
```

---

## Test Run Parameters (`run_classification.py`)

Use `run_classification.py` to run any combination of datasets, representations, architectures, and acoustic degradations via **CLI flags** or a **JSON config file** (`--config`).

### Core Selection & Orchestration

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--config` | path | `None` | JSON sweep file (see [`configs/example_sweep.json`](configs/example_sweep.json)) |
| `--datasets` | `esc50`, `ravdess`, `urbansound8k` | `esc50 ravdess` | One or more datasets to evaluate |
| `--modes` | `fdlp`, `fdlp_nonorm`, `mel`, `fusion` | `fdlp mel` | Feature representations to evaluate |
| `--archs` | `cnn2d`, `bigru` | `cnn2d` | Model backbones (`ConvBackbone` 2D CNN or BiGRU+Attn) |
| `--nbands` | `int [...]` | `36` | One or more Mel sub-band counts to extract and run |
| `--fusion-type` | `gated`, `concat` | `gated` | Branch fusion method when `fusion` mode is used |
| `--skip-prep` | flag | `False` | Skip feature extraction (fail if cache is missing) |
| `--skip-completed` | flag | `False` | Resume safely by skipping `exp_name`s already in log CSV |
| `--no-checkpoints` | flag | `False` | Skip saving best fold `.pt` weights |
| `--dry-run` | flag | `False` | Print planned runs without executing |

### Feature Extraction & Acoustic Degradation

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--workers` | `int` | script default | Parallel CPU workers for `prepare_features.py` |
| `--ar-solver` | `normal_eq`, `lstsq` | `normal_eq` | AR solver for FDLP envelope fitting |
| `--noise-type` | `clean`, `white`, `pink` | `clean` | Additive noise profile |
| `--snr-db` | `float` | `None` | Signal-to-noise ratio in dB when noise is enabled |
| `--reverb-rt60` | `float` | `None` | Synthetic RIR reverberation time (e.g., `0.6`) |
| `--channel` | `clean`, `telephone` | `clean` | Bandpass channel simulation |
| `--noise-comp` | `none`, `floor_sub` | `none` | Sub-band envelope noise-floor subtraction |
| `--seed` | `int` | `42` | Deterministic seed for noise mixing & training |

### Model & Training Hyperparameters

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--epochs` | `int` | runner default | Training epochs per fold |
| `--batch-size` | `int` | runner default | Mini-batch size |
| `--lr` | `float` | `1e-3` | AdamW learning rate (with cosine annealing) |
| `--weight-decay` | `float` | runner default | AdamW weight decay |
| `--channels` | `int [...]` | `64 128 256 512` | Channel widths for `cnn2d` blocks |
| `--gru-hidden` | `int` | `128` | Hidden size for `bigru` |
| `--gru-layers` | `int` | `2` | Number of stacked layers for `bigru` |
| `--dropout` | `float` | runner default | Classifier dropout probability |
| `--pooling` | `avg`, `max`, `avg+max` | `avg+max` | Spatial pooling for `cnn2d` |
| `--label-smoothing` | `float` | `0.05` | Cross-entropy label smoothing |
| `--norm` | `True`, `False`, `per_band`, `none` | runner default | Fold-wise standardization mode (fit on train fold only) |
| `--specaug` | flag | `False` | Enable per-sample SpecAugment (`time_mask_max=24`, zero-fill) |
| `--freq-mask-max` | `int` | `4` | Max frequency mask width when `--specaug` is set |
| `--patience` | `int` | `None` | Early stopping patience (optional) |

### Common CLI Examples

```powershell
# Clean 2x2 Architecture × Representation comparison on ESC-50 and RAVDESS
python run_classification.py --datasets esc50 ravdess --modes fdlp mel --archs cnn2d bigru --nbands 36

# Multi-band sweep across all three datasets with gated fusion
python run_classification.py --datasets esc50 ravdess urbansound8k --modes fdlp mel fusion --nbands 24 36 48 --fusion-type gated

# 10 dB white noise robustness run (resumable, no checkpoints)
python run_classification.py --datasets esc50 ravdess --modes fdlp mel fusion --noise-type white --snr-db 10 --skip-completed --no-checkpoints
```

### Direct Per-Dataset Runners

All three `train_sweep.py` scripts share the same core model definitions (`bias=False` in `Conv2d` with adaptive pooling), `float32` GPU tensors, `bfloat16`/`float16` AMP, and clean/noisy log routing (`acc_delta_vs_clean` computed automatically against matching clean baselines):

```powershell
# ESC-50 (5-fold official CV)
python experiments/esc50/train_sweep.py --cache-dir experiments/esc50/cache_b36 --modes mel fdlp fusion --include-bigru

# RAVDESS (5-fold speaker-disjoint CV)
python experiments/ravdess/train_sweep.py --cache-dir experiments/ravdess/cache_b36 --modes mel fdlp fusion --include-bigru

# UrbanSound8K (10-fold official CV; supports fdlp_nonorm)
python experiments/urbansound8k/train_sweep.py --cache-dir experiments/urbansound8k/cache_b36 --modes mel fdlp fdlp_nonorm fusion

# Summarise logged ESC-50 and RAVDESS benchmarks
python experiments/summarise_benchmarks.py
```

---

## Setting Up an Overnight Run

### Option A: Local Windows Machine (PowerShell)

1. **Verify your config with `--dry-run`:** Confirm the exact queue size, caches, and hyperparameters before leaving it running.
2. **Launch unbuffered with `--skip-completed` and mirror output to a log file:**
   ```powershell
   $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
   python -u run_classification.py --config configs/example_sweep.json --skip-completed 2>&1 | Tee-Object -FilePath overnight.log
   ```
   - If the run is interrupted, re-run the exact same command—`--skip-completed` skips any `exp_name` already written to the CSV logs.
   - Use `--no-checkpoints` if you only need metrics/confusion matrices and want to save disk space.

### Option B: Hosted Cloud GPU (RunPod, Vast.ai, Lambda)

1. **Provision a PyTorch + CUDA instance** (16 GB+ VRAM recommended, 30–50 GB disk).
2. **Clone the repo and install dependencies without overwriting the pre-installed CUDA PyTorch:**
   ```bash
   cd /workspace
   git clone <YOUR_REPO_URL> FDLP_clean
   cd FDLP_clean
   pip install numpy pandas scipy soundfile librosa matplotlib joblib tqdm scikit-learn pytest
   pytest
   ```
3. **Upload pre-built caches (fastest) or download raw datasets onto the pod:**
   ```powershell
   # From local Windows PowerShell
   tar -czf caches.tar.gz experiments/esc50/cache_b36 experiments/ravdess/cache_b36
   scp -P <SSH_PORT> caches.tar.gz root@<POD_IP>:/workspace/FDLP_clean/
   ```
   ```bash
   # On the remote pod
   tar -xzf caches.tar.gz && rm caches.tar.gz
   ```
4. **Run inside `tmux` so SSH disconnects do not kill training:**
   ```bash
   apt-get update && apt-get install -y tmux
   tmux new -s fdlp
   python -u run_classification.py --config configs/example_sweep.json --skip-completed 2>&1 | tee overnight.log
   ```
   - Detach safely: `Ctrl+B`, then `D`.
   - Reattach later: `tmux attach -t fdlp`.
5. **Download results & stop the pod:**
   ```powershell
   scp -P <SSH_PORT> -r root@<POD_IP>:/workspace/FDLP_clean/experiments/esc50/results ./esc50_results_cloud
   scp -P <SSH_PORT> -r root@<POD_IP>:/workspace/FDLP_clean/experiments/ravdess/results ./ravdess_results_cloud
   ```
   Stop/terminate the instance immediately afterward to avoid idle GPU charges.

### Output Logs

Clean and degraded runs are kept separate inside each dataset's ignored `results/` folder:

- `experiments/esc50/results/experiment_log.csv` (`.json`) & `experiment_log_noisy.csv` (`.json`)
- `experiments/ravdess/results/experiment_log_speech.csv` (`.json`) & `experiment_log_speech_noisy.csv` (`.json`)
- `experiments/urbansound8k/results/` (clean and noisy logs + confusion matrices `*_cm.npy`)

---

## Benchmark Results

### Clean Cross-Validation Baselines

All runs below train a 4-block 2D CNN (`64-128-256-512`, `avg+max` pooling) strictly on clean audio:

| Dataset | Folds | Log-Mel | FDLP | Difference (Mel − FDLP) |
| :--- | :---: | :---: | :---: | :---: |
| ESC-50 (50 classes) | 5-fold | 74.05% ± 2.51% | **69.70% ± 3.08%** | **+4.35 percentage points** |
| RAVDESS (8 emotions) | 5-fold | 69.57% ± 3.68% | **66.60% ± 3.50%** | **+2.97 percentage points** |
| UrbanSound8K (10 classes, `nbands=36`, `norm=True`) | 10-fold | 77.63% ± 5.40% | **78.69% ± 5.29%** *(no gain norm)* | **−1.06 percentage points** |

---

## Demo Notebooks

Install Jupyter (`python -m pip install jupyter`) and open either notebook in `demos/`:

- [`demos/FDLP_python.ipynb`](demos/FDLP_python.ipynb) — compares FDLP and STFT Log-Mel spectrograms on a segment capped at 4 seconds.
- [`demos/FDLP_python_full_clip.ipynb`](demos/FDLP_python_full_clip.ipynb) — compares and reconstructs the full clip.

Both use `ar_solver="lstsq"` and automatically generate a synthetic test clip (`demo_synthetic.wav`) by default; set `USER_AUDIO` to use your own `.wav` file. Outputs go to the ignored `Output_file/` directory.

---

## Attribution & Licenses

Licensed under the [GNU General Public License v3](LICENSE). The FDLP implementation is based on Sriram Ganapathy, *Signal Analysis Using Autoregressive Models of Amplitude Modulation*, PhD dissertation, Johns Hopkins University, 2012.

Third-party datasets (audio not redistributed):

- **ESC-50:** CC BY-NC 3.0 (ESC-10: CC BY 3.0). Cite K. J. Piczak, *Proc. ACM Multimedia*, 2015, [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390). [Official repository](https://github.com/karoldvl/ESC-50).
- **RAVDESS:** CC BY-NC-SA 4.0. Cite S. R. Livingstone & F. A. Russo, *PLOS ONE*, 13(5), e0196391, 2018, [doi:10.1371/journal.pone.0196391](https://doi.org/10.1371/journal.pone.0196391). [Dataset page](https://smartlaboratory.org/resources/speech-song-database-ravdess/) · [Zenodo](https://zenodo.org/records/1188976).
- **UrbanSound8K:** Non-commercial research use only. Cite J. Salamon, C. Jacoby, & J. P. Bello, *Proc. ACM Multimedia*, 2014, [doi:10.1145/2647868.2655045](https://doi.org/10.1145/2647868.2655045).