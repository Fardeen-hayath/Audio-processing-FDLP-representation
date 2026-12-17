"""Prepare Log-Mel, Gain-Normalized FDLP, and Unnormalized FDLP caches for UrbanSound8K."""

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

from fdlp import ARSolver, generate_env_feats  # noqa: E402

SAMPLE_RATE = 16000
DURATION_SECONDS = 4.0
TARGET_LEN = int(SAMPLE_RATE * DURATION_SECONDS)
TARGET_FRAMES = 400
DEFAULT_NBANDS = 36
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "UrbanSound8K"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache_b36"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Extracted UrbanSound8K directory containing audio/ and metadata/.",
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
        help="Skip Log-Mel extraction (avoids librosa overhead).",
    )
    parser.add_argument(
        "--pad-mode",
        choices=("repeat", "zero"),
        default="repeat",
        help="Padding strategy for clips shorter than 4.0 seconds (default: repeat).",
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


def load_and_fix_audio(wav_path: Path, pad_mode: str = "repeat") -> np.ndarray:
    wav, sr = sf.read(wav_path, dtype="float64", always_2d=True)
    wav = wav.mean(axis=1)

    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g)

    wav = wav - np.mean(wav)

    if len(wav) > TARGET_LEN:
        wav = wav[:TARGET_LEN]
    elif len(wav) < TARGET_LEN:
        if len(wav) == 0:
            wav = np.zeros(TARGET_LEN, dtype=np.float64)
        elif pad_mode == "repeat":
            reps = int(math.ceil(TARGET_LEN / len(wav)))
            wav = np.tile(wav, reps)[:TARGET_LEN]
        else:
            wav = np.pad(wav, (0, TARGET_LEN - len(wav)), mode="constant")

    return wav.astype(np.float32)


def _extract_mel_400(wav: np.ndarray, nbands: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=wav.astype(np.float32),
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=nbands,
        fmin=20.0,
        fmax=SAMPLE_RATE / 2.0,
        power=2.0,
    )
    mel = mel[:, :TARGET_FRAMES]
    if mel.shape[1] < TARGET_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, TARGET_FRAMES - mel.shape[1])), mode="edge")
    return np.log(np.maximum(mel, 1e-12)).astype(np.float32)


def _extract_fdlp_400(
    wav: np.ndarray,
    ar_solver: ARSolver,
    nbands: int,
    do_gain_norm: bool,
    noise_comp: str,
) -> np.ndarray:
    pcm = (wav[np.newaxis, :].astype(np.float64) * (2**15))
    feats = generate_env_feats(
        pcm, sr=SAMPLE_RATE, ar_solver=ar_solver, nbands=nbands, do_gain_norm=do_gain_norm
    )
    feats = compensate_fdlp_envelope(feats, mode=noise_comp)
    feats = feats[:, :TARGET_FRAMES]
    if feats.shape[1] < TARGET_FRAMES:
        feats = np.pad(feats, ((0, 0), (0, TARGET_FRAMES - feats.shape[1])), mode="edge")
    return np.log(np.maximum(feats, 1e-12)).astype(np.float32)


def _process_item(
    task: tuple[Path, ARSolver, int, str, bool, str, float | None, float | None, str, str, int],
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    (
        wav_path,
        ar_solver,
        nbands,
        pad_mode,
        fdlp_only,
        noise_type,
        snr_db,
        reverb_rt60,
        channel,
        noise_comp,
        seed,
    ) = task

    audio = load_and_fix_audio(wav_path, pad_mode=pad_mode)
    audio = apply_reverb_rir(audio, rt60=reverb_rt60, seed=seed)
    audio = apply_channel_filter(audio, channel=channel)
    audio = add_noise_at_snr(audio, noise_type=noise_type, snr_db=snr_db, seed=seed)

    log_mel = None if fdlp_only else _extract_mel_400(audio, nbands=nbands)
    fdlp_norm = _extract_fdlp_400(
        audio, ar_solver=ar_solver, nbands=nbands, do_gain_norm=True, noise_comp=noise_comp
    )
    fdlp_nonorm = _extract_fdlp_400(
        audio, ar_solver=ar_solver, nbands=nbands, do_gain_norm=False, noise_comp=noise_comp
    )
    return log_mel, fdlp_norm, fdlp_nonorm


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

    required = ("X_fdlp.npy", "X_fdlp_nonorm.npy", "y.npy", "folds.npy", "classes.txt")
    if not args.fdlp_only:
        required = ("X_mel.npy",) + required
    if all((cache_dir / name).is_file() for name in required):
        print(f"All UrbanSound8K feature caches already exist under {cache_dir}; leaving them unchanged.")
        return

    meta_path = data_dir / "metadata" / "UrbanSound8K.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"UrbanSound8K metadata not found at {meta_path}. Download and extract "
            "UrbanSound8K, then pass --data-dir pointing to its root."
        )

    df = pd.read_csv(meta_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir != default_cache:
        for base_name in ("y.npy", "folds.npy", "classes.txt"):
            _copy_if_present(default_cache / base_name, cache_dir / base_name)
        if nbands == DEFAULT_NBANDS and is_clean_condition:
            _copy_if_present(default_cache / "X_mel.npy", cache_dir / "X_mel.npy")

    need_mel = (not args.fdlp_only) and not (cache_dir / "X_mel.npy").is_file()

    tags = [f"nbands={nbands}", f"pad={args.pad_mode}", args.noise_type]
    if args.snr_db is not None:
        tags.append(f"{args.snr_db}dB")
    if args.reverb_rt60:
        tags.append(f"rt60={args.reverb_rt60}s")
    if args.channel != "clean":
        tags.append(args.channel)
    if args.noise_comp != "none":
        tags.append(f"comp={args.noise_comp}")
    desc = f"Extracting US8K ({', '.join(tags)})"

    tasks = [
        (
            data_dir / "audio" / f"fold{row.fold}" / row.slice_file_name,
            ar_solver,
            nbands,
            args.pad_mode,
            not need_mel,
            args.noise_type,
            args.snr_db,
            args.reverb_rt60,
            args.channel,
            args.noise_comp,
            args.seed + idx,
        )
        for idx, row in enumerate(df.itertuples(index=False))
    ]

    n_samples = len(tasks)
    X_mel = np.empty((n_samples, nbands, TARGET_FRAMES), dtype=np.float32) if need_mel else None
    X_fdlp = np.empty((n_samples, nbands, TARGET_FRAMES), dtype=np.float32)
    X_fdlp_nonorm = np.empty((n_samples, nbands, TARGET_FRAMES), dtype=np.float32)

    start = time.time()
    print(f"Warming up on 1 clip before starting {args.workers} workers...", flush=True)
    mel_0, fdlp_0, fdlp_nn_0 = _process_item(tasks[0])
    if X_mel is not None and mel_0 is not None:
        X_mel[0] = mel_0
    X_fdlp[0] = fdlp_0
    X_fdlp_nonorm[0] = fdlp_nn_0

    pbar = tqdm(
        total=n_samples,
        initial=1,
        desc=desc,
        disable=False,
        mininterval=0.5,
        file=sys.stdout,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for offset, (mel_i, fdlp_i, fdlp_nn_i) in enumerate(
            executor.map(_process_item, tasks[1:], chunksize=1),
            start=1,
        ):
            if X_mel is not None and mel_i is not None:
                X_mel[offset] = mel_i
            X_fdlp[offset] = fdlp_i
            X_fdlp_nonorm[offset] = fdlp_nn_i
            pbar.update(1)
    pbar.close()

    if X_mel is not None:
        np.save(cache_dir / "X_mel.npy", X_mel)
    np.save(cache_dir / "X_fdlp.npy", X_fdlp)
    np.save(cache_dir / "X_fdlp_nonorm.npy", X_fdlp_nonorm)

    if not (cache_dir / "y.npy").is_file():
        np.save(cache_dir / "y.npy", df["classID"].to_numpy(dtype=np.int64))
    if not (cache_dir / "folds.npy").is_file():
        np.save(cache_dir / "folds.npy", df["fold"].to_numpy(dtype=np.int64))
    if not (cache_dir / "classes.txt").is_file():
        class_names = (
            df[["classID", "class"]]
            .drop_duplicates()
            .sort_values("classID")["class"]
            .tolist()
        )
        (cache_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print(
        f"Saved {n_samples} UrbanSound8K samples ({', '.join(tags)}, shape={X_fdlp.shape}) "
        f"to {cache_dir} in {time.time() - start:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()