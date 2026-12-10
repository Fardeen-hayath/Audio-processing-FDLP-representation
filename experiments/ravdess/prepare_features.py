"""Prepare Log-Mel and FDLP caches with speaker-disjoint RAVDESS folds (clean, noisy, reverb, channel)."""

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
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import ARSolver, generate_env_feats, melfcc_python


SAMPLE_RATE = 16000
DURATION_SECONDS = 3.5
TARGET_LEN = int(SAMPLE_RATE * DURATION_SECONDS)
N_BANDS = 36
TARGET_FRAMES = 350
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "raw_wavs",
        help="RAVDESS audio directory (searched recursively).",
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
        default=N_BANDS,
        help=f"Number of Mel sub-bands for Log-Mel and FDLP (default: {N_BANDS}).",
    )
    parser.add_argument(
        "--include-non-speech",
        action="store_true",
        help="Include song files; by default only modality 03 speech is used.",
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
    # Match RMS energy of dry signal so convolution does not alter global loudness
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

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    gain = np.sqrt(target_noise_power / noise_power)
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

    if original_sr == SAMPLE_RATE:
        resampled = audio
    elif original_sr == 44100:
        resampled = resample_poly(audio, up=160, down=441)
    else:
        resampled = librosa.resample(
            audio, orig_sr=original_sr, target_sr=SAMPLE_RATE
        )

    if len(resampled) < TARGET_LEN:
        resampled = np.pad(resampled, (0, TARGET_LEN - len(resampled)))
    else:
        resampled = resampled[:TARGET_LEN]
    return resampled.astype(np.float32)


def extract_pair(
    audio: np.ndarray,
    ar_solver: ARSolver,
    nbands: int = N_BANDS,
    noise_comp: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    _, mel_spectrum, _ = melfcc_python(
        audio,
        sr=SAMPLE_RATE,
        wintime=0.025,
        hoptime=0.010,
        minfreq=0,
        maxfreq=SAMPLE_RATE // 2,
        nbands=nbands,
    )
    log_mel = np.log(np.maximum(mel_spectrum, 1e-10))
    log_mel = librosa.util.fix_length(log_mel, size=TARGET_FRAMES, axis=1)

    pcm_samples = (audio[np.newaxis, :] * (2**15)).astype(np.float64)
    fdlp_features = generate_env_feats(
        pcm_samples, sr=SAMPLE_RATE, nochan=1, ar_solver=ar_solver, nbands=nbands
    )
    fdlp_features = compensate_fdlp_envelope(fdlp_features, mode=noise_comp)
    log_fdlp = np.log(np.maximum(fdlp_features, 1e-12))
    log_fdlp = librosa.util.fix_length(log_fdlp, size=TARGET_FRAMES, axis=1)
    return log_mel.astype(np.float32), log_fdlp.astype(np.float32)


def _process_file(
    wav_path: Path,
    ar_solver: ARSolver,
    nbands: int,
    noise_type: str,
    snr_db: float | None,
    reverb_rt60: float | None,
    channel: str,
    noise_comp: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    audio = load_and_fix_audio(wav_path)
    audio = apply_reverb_rir(audio, rt60=reverb_rt60, seed=seed)
    audio = apply_channel_filter(audio, channel=channel)
    audio = add_noise_at_snr(audio, noise_type=noise_type, snr_db=snr_db, seed=seed)
    return extract_pair(audio, ar_solver, nbands=nbands, noise_comp=noise_comp)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.nbands < 2:
        raise ValueError("--nbands must be at least 2")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.noise_type != "clean" and args.snr_db is None:
        raise ValueError("--snr-db is required when --noise-type is not 'clean'")

    audio_dir = args.audio_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    default_cache = DEFAULT_CACHE_DIR.expanduser().resolve()

    cache_names = ("X_mel.npy", "X_fdlp.npy", "y.npy", "folds.npy")
    if all((cache_dir / name).is_file() for name in cache_names):
        print(f"All RAVDESS feature caches already exist under {cache_dir}; leaving them unchanged.")
        return

    if not audio_dir.is_dir():
        raise FileNotFoundError(
            f"RAVDESS audio directory not found: {audio_dir}. Download and "
            "extract RAVDESS, then pass --audio-dir pointing to its audio files."
        )
    wav_files = sorted(audio_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {audio_dir}")

    selected_paths: list[Path] = []
    labels: list[int] = []
    folds: list[int] = []
    skipped = 0
    ar_solver: ARSolver = args.ar_solver
    nbands = args.nbands
    is_clean_condition = (
        args.noise_type == "clean"
        and (args.reverb_rt60 is None or args.reverb_rt60 <= 0.0)
        and args.channel == "clean"
    )

    for wav_path in wav_files:
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            skipped += 1
            continue
        modality = parts[0]
        if not args.include_non_speech and modality != "03":
            skipped += 1
            continue

        emotion = int(parts[2]) - 1
        actor_id = int(parts[6])
        fold_id = ((actor_id - 1) % 5) + 1
        selected_paths.append(wav_path)
        labels.append(emotion)
        folds.append(fold_id)

    if not labels:
        raise ValueError(f"No eligible RAVDESS speech files found under {audio_dir}")

    start = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)

    if cache_dir != default_cache:
        for base_name in ("y.npy", "folds.npy"):
            _copy_if_present(default_cache / base_name, cache_dir / base_name)
        if nbands == N_BANDS and is_clean_condition:
            _copy_if_present(default_cache / "X_mel.npy", cache_dir / "X_mel.npy")

    tags = [f"nbands={nbands}", args.noise_type]
    if args.snr_db is not None:
        tags.append(f"{args.snr_db}dB")
    if args.reverb_rt60:
        tags.append(f"rt60={args.reverb_rt60}s")
    if args.channel != "clean":
        tags.append(args.channel)
    if args.noise_comp != "none":
        tags.append(f"comp={args.noise_comp}")
    desc = f"Extracting RAVDESS ({', '.join(tags)})"

    results = Parallel(n_jobs=args.workers)(
        delayed(_process_file)(
            wav_path,
            ar_solver=ar_solver,
            nbands=nbands,
            noise_type=args.noise_type,
            snr_db=args.snr_db,
            reverb_rt60=args.reverb_rt60,
            channel=args.channel,
            noise_comp=args.noise_comp,
            seed=args.seed + index,
        )
        for index, wav_path in enumerate(
            tqdm(selected_paths, total=len(selected_paths), desc=desc),
            start=1,
        )
    )

    if not (cache_dir / "X_mel.npy").is_file():
        np.save(cache_dir / "X_mel.npy", np.stack([item[0] for item in results]).astype(np.float32))
    np.save(cache_dir / "X_fdlp.npy", np.stack([item[1] for item in results]).astype(np.float32))

    if not (cache_dir / "y.npy").is_file():
        np.save(cache_dir / "y.npy", np.asarray(labels, dtype=np.int64))
    if not (cache_dir / "folds.npy").is_file():
        np.save(cache_dir / "folds.npy", np.asarray(folds, dtype=np.int64))

    print(
        f"Saved {len(labels)} samples ({', '.join(tags)}) to {cache_dir} "
        f"(skipped {skipped}; five actor-disjoint folds) in {time.time() - start:.1f}s."
    )


if __name__ == "__main__":
    main()