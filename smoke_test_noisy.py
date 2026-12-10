"""Fast end-to-end smoke test for noisy feature mixing, training sweeps, and CSV/JSON logging."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.esc50.train_sweep import run_experiment as run_esc50
from experiments.ravdess.prepare_features import add_noise_at_snr
from experiments.ravdess.train_sweep import run_experiment as run_ravdess


def _make_dummy_cache(cache_dir: Path, n_samples: int, n_bands: int, n_frames: int, n_classes: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_mel = rng.standard_normal((n_samples, n_bands, n_frames)).astype(np.float32)
    x_fdlp = rng.standard_normal((n_samples, n_bands, n_frames)).astype(np.float32)
    y = np.arange(n_samples, dtype=np.int64) % n_classes
    folds = (np.arange(n_samples, dtype=np.int64) % 5) + 1
    np.save(cache_dir / "X_mel.npy", x_mel)
    np.save(cache_dir / "X_fdlp.npy", x_fdlp)
    np.save(cache_dir / "y.npy", y)
    np.save(cache_dir / "folds.npy", folds)


def verify_snr_helper() -> None:
    rng = np.random.default_rng(0)
    clean = rng.standard_normal(16000).astype(np.float32)
    for noise_type in ("white", "pink"):
        for target_snr in (20.0, 10.0, 0.0):
            noisy = add_noise_at_snr(clean, noise_type=noise_type, snr_db=target_snr, seed=123)
            noise_est = noisy - clean
            actual_snr = 10.0 * np.log10(np.mean(clean**2) / np.mean(noise_est**2))
            assert abs(actual_snr - target_snr) < 0.05, (
                f"SNR mismatch for {noise_type}: expected {target_snr}, got {actual_snr:.3f}"
            )
    print("[PASS] add_noise_at_snr verified for white & pink noise across 20, 10, 0 dB.")


def verify_dataset_runner(
    label: str,
    runner,
    tmp_dir: Path,
    clean_baseline_exp: str,
    n_bands: int,
    n_frames: int,
    n_classes: int,
) -> None:
    clean_cache = tmp_dir / f"{label}_clean"
    noisy_cache = tmp_dir / f"{label}_noisy_white_10dB"
    _make_dummy_cache(clean_cache, n_samples=25, n_bands=n_bands, n_frames=n_frames, n_classes=n_classes, seed=10)
    _make_dummy_cache(noisy_cache, n_samples=25, n_bands=n_bands, n_frames=n_frames, n_classes=n_classes, seed=20)

    smoke_csv = tmp_dir / f"{label}_noisy_smoke.csv"
    smoke_json = tmp_dir / f"{label}_noisy_smoke.json"

    for mode in ("mel", "fdlp", "fusion"):
        runner(
            exp_name=f"{label}_smoke_{mode}_white_10dB",
            mode=mode,
            fusion_type="gated",
            epochs=1,
            lr=1e-3,
            weight_decay=1e-4,
            channels=(8, 16),
            dropout=0.1,
            pooling="avg+max",
            label_smoothing=0.05,
            norm=True,
            specaug=False,
            cache_dir=str(clean_cache),
            test_cache_dir=str(noisy_cache),
            nbands=n_bands,
            condition="clean_train_noisy_test",
            noise_type="white",
            snr_db=10.0,
            clean_baseline_exp=clean_baseline_exp if mode != "fusion" else None,
            log_csv=str(smoke_csv),
            log_json=str(smoke_json),
        )

    assert smoke_csv.is_file() and smoke_json.is_file(), f"{label}: smoke log files were not created."
    df = pd.read_csv(smoke_csv)
    records = json.loads(smoke_json.read_text(encoding="utf-8"))

    assert len(df) == 3 and len(records) == 3, f"{label}: expected 3 logged rows, got {len(df)}"
    required_cols = {
        "dataset", "condition", "noise_type", "snr_db", "exp_name",
        "mode", "mean_acc", "std_acc", "acc_delta_vs_clean", "test_cache_dir",
    }
    missing = required_cols - set(df.columns)
    assert not missing, f"{label}: missing columns in CSV: {missing}"
    assert (df["condition"] == "clean_train_noisy_test").all()
    assert (df["noise_type"] == "white").all()
    assert (df["snr_db"] == 10.0).all()
    assert pd.notnull(df.loc[df["mode"] == "mel", "acc_delta_vs_clean"]).all(), (
        f"{label}: acc_delta_vs_clean failed to match clean baseline '{clean_baseline_exp}'"
    )
    print(f"[PASS] {label.upper()} runner & noisy CSV/JSON schema verified ({len(df)} runs).")


def main() -> None:
    t0 = time.time()
    verify_snr_helper()

    tmp_root = Path(tempfile.mkdtemp(prefix="fdlp_noisy_smoke_"))
    try:
        verify_dataset_runner(
            label="ravdess",
            runner=run_ravdess,
            tmp_dir=tmp_root,
            clean_baseline_exp="ravdess_mel_e80_do42_avgmax_ls005_ch64-128-256-512_do0.42_pool-avg+max_ls0.05_norm1",
            n_bands=36,
            n_frames=64,
            n_classes=8,
        )
        verify_dataset_runner(
            label="esc50",
            runner=run_esc50,
            tmp_dir=tmp_root,
            clean_baseline_exp="esc50_b36_mel_e60_lr1e-3_wd1e-4_do35_ls005_norm1",
            n_bands=36,
            n_frames=64,
            n_classes=50,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print(f"\nALL SMOKE TESTS PASSED in {time.time() - t0:.1f}s! Ready for run_overnight_all.py.")


if __name__ == "__main__":
    main()