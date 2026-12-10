"""Prepare raw, Log-Mel, and FDLP caches for the ESC-50 benchmark (clean & noisy)."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import ARSolver, extract_all, generate_env_feats, melfcc_python

SAMPLE_RATE = 16000
TARGET_LEN = SAMPLE_RATE * 5
TARGET_FRAMES = 500
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ESC-50-master",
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
        default=36,
        help="Number of Mel sub-bands for Log-Mel and FDLP extraction (default: 36).",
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
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for deterministic noise mixing.",
    )
    return parser.parse_args(argv)


def _copy_if_present(src: Path, dst: Path) -> None:
    if src.is_file() and not dst.exists():
        shutil.copy2(src, dst)


def add_noise_at_snr(audio: np.ndarray, noise_type: str, snr_db: float | None, seed: int) -> np.ndarray:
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


def _extract_noisy_item(
    wav_path: Path,
    ar_solver: ARSolver,
    nbands: int,
    noise_type: str,
    snr_db: float | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    audio, original_sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if original_sr == SAMPLE_RATE:
        resampled = audio
    elif original_sr == 44100:
        resampled = resample_poly(audio, up=160, down=441)
    else:
        resampled = librosa.resample(audio, orig_sr=original_sr, target_sr=SAMPLE_RATE)

    if len(resampled) < TARGET_LEN:
        resampled = np.pad(resampled, (0, TARGET_LEN - len(resampled)))
    else:
        resampled = resampled[:TARGET_LEN]

    noisy = add_noise_at_snr(resampled.astype(np.float32), noise_type=noise_type, snr_db=snr_db, seed=seed)

    _, mel_spectrum, _ = melfcc_python(
        noisy, sr=SAMPLE_RATE, wintime=0.025, hoptime=0.010, minfreq=0, maxfreq=SAMPLE_RATE // 2, nbands=nbands
    )
    log_mel = librosa.util.fix_length(np.log(np.maximum(mel_spectrum, 1e-10)), size=TARGET_FRAMES, axis=1)

    pcm_samples = (noisy[np.newaxis, :] * (2**15)).astype(np.float64)
    fdlp_feats = generate_env_feats(pcm_samples, sr=SAMPLE_RATE, nochan=1, ar_solver=ar_solver, nbands=nbands)
    log_fdlp = librosa.util.fix_length(np.log(np.maximum(fdlp_feats, 1e-12)), size=TARGET_FRAMES, axis=1)
    return noisy, log_mel.astype(np.float32), log_fdlp.astype(np.float32)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.nbands < 2:
        raise ValueError("--nbands must be at least 2")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.noise_type != "clean" and args.snr_db is None:
        raise ValueError("--snr-db is required when --noise-type is not 'clean'")

    dataset_dir = args.dataset_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    default_cache = DEFAULT_CACHE_DIR.expanduser().resolve()
    nbands = args.nbands
    ar_solver: ARSolver = args.ar_solver

    cache_names = ("X_mel.npy", "X_fdlp.npy", "y.npy", "folds.npy", "esc10.npy")
    if all((cache_dir / name).is_file() for name in cache_names):
        print(f"All ESC-50 feature caches already exist under {cache_dir}; leaving them unchanged.")
        return

    metadata_path = dataset_dir / "meta" / "esc50.csv"
    audio_dir = dataset_dir / "audio"
    if not metadata_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(
            f"ESC-50 data not found under {dataset_dir}. Download and extract "
            "ESC-50, then pass --dataset-dir pointing to its root."
        )

    metadata = pd.read_csv(metadata_path)
    audio_paths = [audio_dir / filename for filename in metadata["filename"]]
    missing = [path for path in audio_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ESC-50 audio is incomplete: {len(missing)} files are missing; "
            f"first missing file: {missing[0]}"
        )

    start = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if cache_dir != default_cache:
        for base_name in ("y.npy", "folds.npy", "esc10.npy"):
            _copy_if_present(default_cache / base_name, cache_dir / base_name)
        if args.noise_type == "clean":
            _copy_if_present(default_cache / "X_raw.npy", cache_dir / "X_raw.npy")
            if nbands == 36:
                _copy_if_present(default_cache / "X_mel.npy", cache_dir / "X_mel.npy")

    need_raw_and_mel = not (
        (cache_dir / "X_raw.npy").is_file() and (cache_dir / "X_mel.npy").is_file()
    )

    desc = f"Extracting ESC-50 (nbands={nbands}, {args.noise_type}"
    if args.snr_db is not None:
        desc += f"@{args.snr_db}dB"
    desc += ")"

    if args.noise_type == "clean":
        results = Parallel(n_jobs=args.workers)(
            delayed(extract_all)(path, ar_solver=ar_solver, nbands=nbands)
            for path in tqdm(audio_paths, total=len(audio_paths), desc=desc)
        )
    else:
        results = Parallel(n_jobs=args.workers)(
            delayed(_extract_noisy_item)(
                path,
                ar_solver=ar_solver,
                nbands=nbands,
                noise_type=args.noise_type,
                snr_db=args.snr_db,
                seed=args.seed + idx,
            )
            for idx, path in enumerate(tqdm(audio_paths, total=len(audio_paths), desc=desc))
        )

    if need_raw_and_mel:
        np.save(cache_dir / "X_raw.npy", np.stack([item[0] for item in results]).astype(np.float32))
        np.save(cache_dir / "X_mel.npy", np.stack([item[1] for item in results]).astype(np.float32))
    np.save(cache_dir / "X_fdlp.npy", np.stack([item[2] for item in results]).astype(np.float32))

    if not (cache_dir / "y.npy").is_file():
        np.save(cache_dir / "y.npy", metadata["target"].to_numpy(dtype=np.int64))
    if not (cache_dir / "folds.npy").is_file():
        np.save(cache_dir / "folds.npy", metadata["fold"].to_numpy(dtype=np.int64))
    if not (cache_dir / "esc10.npy").is_file():
        np.save(cache_dir / "esc10.npy", metadata["esc10"].to_numpy(dtype=bool))

    print(f"Saved ESC-50 caches (nbands={nbands}, {args.noise_type}) to {cache_dir} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()