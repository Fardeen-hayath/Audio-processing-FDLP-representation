"""Prepare raw, Log-Mel, and FDLP caches for the ESC-50 benchmark."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fdlp import ARSolver, extract_all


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
    return parser.parse_args(argv)


def _copy_if_present(src: Path, dst: Path) -> None:
    if src.is_file() and not dst.exists():
        shutil.copy2(src, dst)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.nbands < 2:
        raise ValueError("--nbands must be at least 2")

    dataset_dir = args.dataset_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    default_cache = DEFAULT_CACHE_DIR.expanduser().resolve()
    nbands = args.nbands
    ar_solver: ARSolver = args.ar_solver

    cache_names = ("X_raw.npy", "X_mel.npy", "X_fdlp.npy", "y.npy", "folds.npy", "esc10.npy")
    cache_paths = [cache_dir / name for name in cache_names]
    if all(path.is_file() for path in cache_paths):
        print(f"All ESC-50 feature caches already exist under {cache_dir}; leaving them unchanged.")
        return

    metadata_path = dataset_dir / "meta" / "esc50.csv"
    audio_dir = dataset_dir / "audio"
    if not metadata_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(
            f"ESC-50 data not found under {dataset_dir}. Download and extract "
            "ESC-50, then pass --dataset-dir pointing to its root."
        )
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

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

    # Reuse existing base arrays when building a band-specific cache directory
    if cache_dir != default_cache:
        for base_name in ("X_raw.npy", "y.npy", "folds.npy", "esc10.npy"):
            _copy_if_present(default_cache / base_name, cache_dir / base_name)
        if nbands == 36:
            _copy_if_present(default_cache / "X_mel.npy", cache_dir / "X_mel.npy")

    need_raw_and_mel = not (
        (cache_dir / "X_raw.npy").is_file() and (cache_dir / "X_mel.npy").is_file()
    )

    results = Parallel(n_jobs=args.workers)(
        delayed(extract_all)(path, ar_solver=ar_solver, nbands=nbands)
        for path in tqdm(
            audio_paths,
            total=len(audio_paths),
            desc=f"Extracting ESC-50 (nbands={nbands})",
        )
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

    print(f"Saved ESC-50 caches (nbands={nbands}) to {cache_dir} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()