"""Prepare raw, Log-Mel, and FDLP caches for the ESC-50 benchmark (clean, noisy, reverb, channel)."""

from __future__ import annotations

import os

# Must be set before importing numpy / scipy / librosa so worker processes do not oversubscribe threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import ARSolver, generate_env_feats, melfcc_python  # noqa: E402

SAMPLE_RATE = 16000
DURATION_SECONDS = 5.0
TARGET_LEN = int(SAMPLE_RATE * DURATION_SECONDS)
TARGET_FRAMES = 500
DEFAULT_NBANDS = 36
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "ESC-50-master"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        "--dataset-dir",
        dest="data_dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Extracted ESC-50 dataset directory containing audio/ and meta/.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for generated NumPy feature arrays.",
    )
    parser.add_argument(
        "--nbands",
        type=int,
        default=DEFAULT_NBANDS,
        help=f"Number of Mel sub-bands for Log-Mel and FDLP extraction (default: {DEFAULT_NBANDS}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel feature extraction workers.",
    )
    parser.add_argument(
        "--ar-solver",
        choices=("normal_eq", "lstsq"),
        default="normal_eq",
        help="Autoregressive solver used by FDLP.",
    )
    parser.add_argument(
        "--fdlp-only",
        action="store_true",
        help="Skip Log-Mel extraction and only write FDLP caches (plus labels/folds).",
    )
    parser.add_argument(
        "--noise-type",
        choices=("clean", "white", "pink"),
        default="clean",
        help="Optional additive noise condition (default: clean).",
    )
    parser.add_argument(
        "--snr-db",
        type=float,
        default=None,
        help="Target SNR in dB when --noise-type is not 'clean' (e.g., 20, 10, 5, 0).",
    )
    parser.add_argument(
        "--reverb-rt60",
        type=float,
        default=None,
        help="Optional synthetic Room Impulse Response RT60 in seconds (e.g., 0.3, 0.6).",
    )
    parser.add_argument(
        "--channel",
        choices=("clean", "telephone"),
        default="clean",
        help="Optional channel filter ('telephone' applies 300-3400 Hz bandpass).",
    )
    parser.add_argument(
        "--noise-comp",
        choices=("none", "floor_sub"),
        default="none",
        help="Optional sub-band FDLP envelope noise-floor compensation before log compression.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for deterministic noise/RIR generation.",
    )
    return parser.parse_args(argv)


def _copy_if_present(src: Path, dst: Path) -> None:
    if src.is_file() and not dst.exists():
        shutil.copy2(src, dst)


def apply_reverb_rir(audio: np.ndarray, rt60: float | None, seed: int) -> np.ndarray:
    if rt60 is None or rt60 <= 0.0:
        return audio
    rng = np.random.default_rng(seed + 100_000)
    rir_len = max(16, int(SAMPLE_RATE * rt60))
    t = np.arange(rir_len, dtype=np.float64) / SAMPLE_RATE
    decay = np.exp(-6.907755278982137 * t / rt60)
    rir = rng.standard_normal(rir_len) * decay
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir**2)) + 1e-12
    rev = fftconvolve(audio.astype(np.float64), rir, mode="full")[: len(audio)]
    dry_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    rev_rms = float(np.sqrt(np.mean(rev**2)))
    if dry_rms > 1e-12 and rev_rms > 1e-12:
        rev *= dry_rms / rev_rms
    return rev.astype(np.float32)


def apply_channel_filter(audio: np.ndarray, channel: str) -> np.ndarray:
    if channel == "clean":
        return audio
    if channel == "telephone":
        sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        return sosfilt(sos, audio.astype(np.float64)).astype(np.float32)
    raise ValueError(f"Unsupported channel: {channel!r}")


def add_noise_at_snr(
    audio: np.ndarray,
    noise_type: str,
    snr_db: float | None,
    seed: int,
) -> np.ndarray:
    if noise_type == "clean":
        return audio
    if snr_db is None:
        raise ValueError("--snr-db must be provided when --noise-type is not 'clean'")

    rng = np.random.default_rng(seed)
    n = len(audio)
    if noise_type == "white":
        noise = rng.standard_normal(n).astype(np.float32)
    elif noise_type == "pink":
        white = rng.standard_normal(n)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
        noise = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")

    sig_power = float(np.mean(audio.astype(np.float64) ** 2))
    noise_power = float(np.mean(noise.astype(np.float64) ** 2))
    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return audio

    gain = np.sqrt((sig_power / (10.0 ** (snr_db / 10.0))) / noise_power)
    return (audio + gain * noise).astype(np.float32)


def compensate_fdlp_envelope(
    fdlp_features: np.ndarray,
    mode: str = "none",
    alpha: float = 0.90,
    beta: float = 0.05,
    floor_percentile: float = 15.0,
) -> np.ndarray:
    """Suppress additive noise floor in sub-band Hilbert envelopes prior to log compression."""
    if mode == "none":
        return fdlp_features
    if mode == "floor_sub":
        noise_floor = np.percentile(fdlp_features, floor_percentile, axis=1, keepdims=True)
        return np.maximum(fdlp_features - alpha * noise_floor, beta * noise_floor)
    raise ValueError(f"Unsupported noise_comp mode: {mode!r}")


def load_and_fix_audio(wav_path: Path) -> np.ndarray:
    audio, original_sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if original_sr != SAMPLE_RATE:
        g = math.gcd(int(original_sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(original_sr) // g)

    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio.astype(np.float32)


def _process_item(
    task: tuple[Path, ARSolver, int, bool, str, float | None, float | None, str, str, int],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    (
        wav_path,
        ar_solver,
        nbands,
        fdlp_only,
        noise_type,
        snr_db,
        reverb_rt60,
        channel,
        noise_comp,
        seed,
    ) = task

    audio = load_and_fix_audio(wav_path)
    audio = apply_reverb_rir(audio, rt60=reverb_rt60, seed=seed)
    audio = apply_channel_filter(audio, channel=channel)
    audio = add_noise_at_snr(audio, noise_type=noise_type, snr_db=snr_db, seed=seed)

    log_mel: np.ndarray | None = None
    if not fdlp_only:
        _, mel_spectrum, _ = melfcc_python(
            audio,
            sr=SAMPLE_RATE,
            wintime=0.025,
            hoptime=0.010,
            minfreq=0,
            maxfreq=SAMPLE_RATE // 2,
            nbands=nbands,
        )
        log_mel = librosa.util.fix_length(
            np.log(np.maximum(mel_spectrum, 1e-10)), size=TARGET_FRAMES, axis=1
        ).astype(np.float32)

    pcm_samples = (audio[np.newaxis, :] * (2**15)).astype(np.float64)
    fdlp_feats = generate_env_feats(
        pcm_samples, sr=SAMPLE_RATE, nochan=1, ar_solver=ar_solver, nbands=nbands
    )
    fdlp_feats = compensate_fdlp_envelope(fdlp_feats, mode=noise_comp)
    log_fdlp = librosa.util.fix_length(
        np.log(np.maximum(fdlp_feats, 1e-12)), size=TARGET_FRAMES, axis=1
    ).astype(np.float32)

    return audio, log_mel, log_fdlp


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.nbands < 2:
        raise ValueError("--nbands must be at least 2")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.noise_type != "clean" and args.snr_db is None:
        raise ValueError("--snr-db is required when --noise-type is not 'clean'")

    data_dir = args.data_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    default_cache = DEFAULT_CACHE_DIR.expanduser().resolve()
    nbands = args.nbands
    ar_solver: ARSolver = args.ar_solver
    is_clean_condition = (
        args.noise_type == "clean"
        and (args.reverb_rt60 is None or args.reverb_rt60 <= 0.0)
        and args.channel == "clean"
        and args.noise_comp == "none"
    )

    required = ("X_fdlp.npy", "y.npy", "folds.npy", "esc10.npy")
    if not args.fdlp_only:
        required = ("X_mel.npy",) + required
    if all((cache_dir / name).is_file() for name in required):
        print(f"All ESC-50 feature caches already exist under {cache_dir}; leaving them unchanged.")
        return

    metadata_path = data_dir / "meta" / "esc50.csv"
    audio_dir = data_dir / "audio"
    if not metadata_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(
            f"ESC-50 data not found under {data_dir}. Download and extract "
            "ESC-50, then pass --data-dir pointing to its root."
        )

    metadata = pd.read_csv(metadata_path)
    audio_paths = [audio_dir / filename for filename in metadata["filename"]]
    missing = [path for path in audio_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ESC-50 audio is incomplete: {len(missing)} files are missing; "
            f"first missing file: {missing[0]}"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir != default_cache:
        for base_name in ("y.npy", "folds.npy", "esc10.npy"):
            _copy_if_present(default_cache / base_name, cache_dir / base_name)
        if is_clean_condition:
            _copy_if_present(default_cache / "X_raw.npy", cache_dir / "X_raw.npy")
            if nbands == DEFAULT_NBANDS:
                _copy_if_present(default_cache / "X_mel.npy", cache_dir / "X_mel.npy")

    need_raw = not (cache_dir / "X_raw.npy").is_file()
    need_mel = (not args.fdlp_only) and not (cache_dir / "X_mel.npy").is_file()

    tags = [f"nbands={nbands}", args.noise_type]
    if args.snr_db is not None:
        tags.append(f"{args.snr_db}dB")
    if args.reverb_rt60:
        tags.append(f"rt60={args.reverb_rt60}s")
    if args.channel != "clean":
        tags.append(args.channel)
    if args.noise_comp != "none":
        tags.append(f"comp={args.noise_comp}")
    desc = f"Extracting ESC-50 ({', '.join(tags)})"

    tasks = [
        (
            path,
            ar_solver,
            nbands,
            not need_mel,
            args.noise_type,
            args.snr_db,
            args.reverb_rt60,
            args.channel,
            args.noise_comp,
            args.seed + idx,
        )
        for idx, path in enumerate(audio_paths)
    ]

    n_samples = len(tasks)
    X_raw = np.empty((n_samples, TARGET_LEN), dtype=np.float32) if need_raw else None
    X_mel = np.empty((n_samples, nbands, TARGET_FRAMES), dtype=np.float32) if need_mel else None
    X_fdlp = np.empty((n_samples, nbands, TARGET_FRAMES), dtype=np.float32)

    start = time.time()
    print(f"Warming up on 1 clip before starting {args.workers} workers...", flush=True)
    raw_0, mel_0, fdlp_0 = _process_item(tasks[0])
    if X_raw is not None:
        X_raw[0] = raw_0
    if X_mel is not None and mel_0 is not None:
        X_mel[0] = mel_0
    X_fdlp[0] = fdlp_0

    pbar = tqdm(
        total=n_samples,
        initial=1,
        desc=desc,
        disable=False,
        mininterval=0.5,
        file=sys.stdout,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for offset, (raw_i, mel_i, fdlp_i) in enumerate(
            executor.map(_process_item, tasks[1:], chunksize=1),
            start=1,
        ):
            if X_raw is not None:
                X_raw[offset] = raw_i
            if X_mel is not None and mel_i is not None:
                X_mel[offset] = mel_i
            X_fdlp[offset] = fdlp_i
            pbar.update(1)
    pbar.close()

    if X_raw is not None:
        np.save(cache_dir / "X_raw.npy", X_raw)
    if X_mel is not None:
        np.save(cache_dir / "X_mel.npy", X_mel)
    np.save(cache_dir / "X_fdlp.npy", X_fdlp)

    if not (cache_dir / "y.npy").is_file():
        np.save(cache_dir / "y.npy", metadata["target"].to_numpy(dtype=np.int64))
    if not (cache_dir / "folds.npy").is_file():
        np.save(cache_dir / "folds.npy", metadata["fold"].to_numpy(dtype=np.int64))
    if not (cache_dir / "esc10.npy").is_file():
        np.save(cache_dir / "esc10.npy", metadata["esc10"].to_numpy(dtype=bool))

    print(
        f"Saved {n_samples} ESC-50 samples ({', '.join(tags)}, shape={X_fdlp.shape}) "
        f"to {cache_dir} in {time.time() - start:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()