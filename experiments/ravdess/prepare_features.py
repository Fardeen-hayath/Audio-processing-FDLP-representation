"""Prepare Log-Mel and FDLP caches with speaker-disjoint RAVDESS folds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import ARSolver, generate_env_feats, melfcc_python


SAMPLE_RATE = 16000
DURATION_SECONDS = 3.5
TARGET_LEN = int(SAMPLE_RATE * DURATION_SECONDS)
N_BANDS = 36
TARGET_FRAMES = 350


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
        default=Path(__file__).resolve().parent / "cache",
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
        "--ar-solver",
        choices=("normal_eq", "lstsq"),
        default="normal_eq",
        help="Autoregressive solver used by FDLP.",
    )
    return parser.parse_args(argv)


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
    log_fdlp = np.log(np.maximum(fdlp_features, 1e-12))
    log_fdlp = librosa.util.fix_length(log_fdlp, size=TARGET_FRAMES, axis=1)
    return log_mel.astype(np.float32), log_fdlp.astype(np.float32)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    audio_dir = args.audio_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    if not audio_dir.is_dir():
        raise FileNotFoundError(
            f"RAVDESS audio directory not found: {audio_dir}. Download and "
            "extract RAVDESS, then pass --audio-dir pointing to its audio files."
        )
    wav_files = sorted(audio_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {audio_dir}")

    mel_features = []
    fdlp_features = []
    labels = []
    folds = []
    skipped = 0
    ar_solver: ARSolver = args.ar_solver
    nbands = args.nbands

    for index, wav_path in enumerate(wav_files, start=1):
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
        audio = load_and_fix_audio(wav_path)
        mel, fdlp = extract_pair(audio, ar_solver, nbands=nbands)
        mel_features.append(mel)
        fdlp_features.append(fdlp)
        labels.append(emotion)
        folds.append(fold_id)

        if index % 200 == 0:
            print(f"Processed {index}/{len(wav_files)} files...")

    if not labels:
        raise ValueError(f"No eligible RAVDESS speech files found under {audio_dir}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "X_mel.npy", np.stack(mel_features).astype(np.float32))
    np.save(cache_dir / "X_fdlp.npy", np.stack(fdlp_features).astype(np.float32))
    np.save(cache_dir / "y.npy", np.asarray(labels, dtype=np.int64))
    np.save(cache_dir / "folds.npy", np.asarray(folds, dtype=np.int64))
    print(
        f"Saved {len(labels)} samples (nbands={nbands}) to {cache_dir} "
        f"(skipped {skipped}; five actor-disjoint folds)."
    )


if __name__ == "__main__":
    main()