"""Build aligned Log-Mel, Gain-Normalized FDLP, and Unnormalized FDLP caches for UrbanSound8K."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import soundfile as sf
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import generate_env_feats  # noqa: E402

TARGET_SR = 16000
CLIP_SEC = 4.0
TARGET_SAMPLES = int(TARGET_SR * CLIP_SEC)  # 64,000 samples -> 400 frames at 100 Hz
TARGET_FRAMES = 400


def load_and_standardize_audio(fpath: str, pad_mode: str = "repeat") -> np.ndarray:
    wav, sr = sf.read(fpath, dtype="float64", always_2d=True)
    wav = wav.mean(axis=1)

    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, int(sr) // g)

    wav = wav - np.mean(wav)

    if len(wav) > TARGET_SAMPLES:
        wav = wav[:TARGET_SAMPLES]
    elif len(wav) < TARGET_SAMPLES:
        if len(wav) == 0:
            wav = np.zeros(TARGET_SAMPLES, dtype=np.float64)
        elif pad_mode == "repeat":
            reps = int(math.ceil(TARGET_SAMPLES / len(wav)))
            wav = np.tile(wav, reps)[:TARGET_SAMPLES]
        else:
            wav = np.pad(wav, (0, TARGET_SAMPLES - len(wav)), mode="constant")

    return wav.astype(np.float64)


def extract_mel_400(wav: np.ndarray, nbands: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=wav.astype(np.float32),
        sr=TARGET_SR,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=nbands,
        fmin=20.0,
        fmax=TARGET_SR / 2.0,
        power=2.0,
    )
    mel = mel[:, :TARGET_FRAMES]
    if mel.shape[1] < TARGET_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, TARGET_FRAMES - mel.shape[1])), mode="edge")
    return np.log(np.maximum(mel, 1e-12)).astype(np.float32)


def extract_fdlp_400(wav: np.ndarray, nbands: int, do_gain_norm: bool) -> np.ndarray:
    pcm = (wav[np.newaxis, :] * (2 ** 15)).astype(np.float64)
    feats = generate_env_feats(
        pcm, sr=TARGET_SR, ar_solver="normal_eq", nbands=nbands, do_gain_norm=do_gain_norm
    )
    feats = feats[:, :TARGET_FRAMES]
    if feats.shape[1] < TARGET_FRAMES:
        feats = np.pad(feats, ((0, 0), (0, TARGET_FRAMES - feats.shape[1])), mode="edge")
    return np.log(np.maximum(feats, 1e-12)).astype(np.float32)


def _worker(task: tuple[str, int, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fpath, nbands, pad_mode = task
    wav = load_and_standardize_audio(fpath, pad_mode=pad_mode)
    mel = extract_mel_400(wav, nbands=nbands)
    fdlp_norm = extract_fdlp_400(wav, nbands=nbands, do_gain_norm=True)
    fdlp_nonorm = extract_fdlp_400(wav, nbands=nbands, do_gain_norm=False)
    return mel, fdlp_norm, fdlp_nonorm


def main():
    parser = argparse.ArgumentParser(description="Extract Log-Mel and FDLP (norm & nonorm) caches for UrbanSound8K.")
    parser.add_argument("--data-dir", type=str, default="experiments/urbansound8k/data/UrbanSound8K")
    parser.add_argument("--cache-dir", type=str, default="experiments/urbansound8k/cache_b36")
    parser.add_argument("--nbands", type=int, default=36)
    parser.add_argument("--pad-mode", choices=["repeat", "zero"], default="repeat")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    meta_path = os.path.join(args.data_dir, "metadata", "UrbanSound8K.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"UrbanSound8K metadata not found at: {meta_path}")

    df = pd.read_csv(meta_path)
    tasks = [
        (
            os.path.join(args.data_dir, "audio", f"fold{row.fold}", row.slice_file_name),
            args.nbands,
            args.pad_mode,
        )
        for row in df.itertuples(index=False)
    ]

    n_samples = len(tasks)
    X_mel = np.empty((n_samples, args.nbands, TARGET_FRAMES), dtype=np.float32)
    X_fdlp = np.empty((n_samples, args.nbands, TARGET_FRAMES), dtype=np.float32)
    X_fdlp_nonorm = np.empty((n_samples, args.nbands, TARGET_FRAMES), dtype=np.float32)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (mel_i, fdlp_i, fdlp_nn_i) in enumerate(
            tqdm(
                ex.map(_worker, tasks, chunksize=16),
                total=n_samples,
                desc=f"Extracting US8K (nbands={args.nbands}, pad={args.pad_mode})",
            )
        ):
            X_mel[idx] = mel_i
            X_fdlp[idx] = fdlp_i
            X_fdlp_nonorm[idx] = fdlp_nn_i

    os.makedirs(args.cache_dir, exist_ok=True)
    np.save(os.path.join(args.cache_dir, "X_mel.npy"), X_mel)
    np.save(os.path.join(args.cache_dir, "X_fdlp.npy"), X_fdlp)
    np.save(os.path.join(args.cache_dir, "X_fdlp_nonorm.npy"), X_fdlp_nonorm)
    np.save(os.path.join(args.cache_dir, "y.npy"), df["classID"].to_numpy(dtype=np.int64))
    np.save(os.path.join(args.cache_dir, "folds.npy"), df["fold"].to_numpy(dtype=np.int64))

    class_names = (
        df[["classID", "class"]]
        .drop_duplicates()
        .sort_values("classID")["class"]
        .tolist()
    )
    with open(os.path.join(args.cache_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(class_names) + "\n")

    print(
        f"Saved {n_samples} UrbanSound8K samples (nbands={args.nbands}, shape={X_fdlp.shape}) "
        f"to {args.cache_dir} in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()