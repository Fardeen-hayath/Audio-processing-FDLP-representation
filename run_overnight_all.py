import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path
import pandas as pd
import torch

from experiments.esc50.train_sweep import run_experiment as run_esc50
from experiments.ravdess.train_sweep import run_experiment as run_ravdess

REPO_ROOT = Path(__file__).resolve().parent
WIDE = (64, 128, 256, 512)

# ==============================================================================
# COMPACT ~2-HOUR SWEEP CONFIGURATION (6 runs total: 3 RAVDESS + 3 ESC-50)
# ==============================================================================
RUN_RAVDESS = True
RUN_ESC50 = True
INCLUDE_MATCHED_NOISY_TRAIN = False

NBANDS = 36
NOISE_TYPES = ["white"]
SNRS = [10]


def _resolve_clean_cache(dataset_name: str, nbands: int = NBANDS) -> str:
    """Prefer cache_b{nbands} if present, otherwise fall back to default cache/."""
    band_cache = REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}"
    if (band_cache / "X_fdlp.npy").exists() and (band_cache / "X_mel.npy").exists():
        return str(band_cache)
    return str(REPO_ROOT / "experiments" / dataset_name / "cache")


def _noisy_cache_dir(dataset_name: str, noise_type: str, snr_db: int | float, nbands: int = NBANDS) -> str:
    snr_tag = f"{int(snr_db) if float(snr_db).is_integer() else snr_db}dB"
    return str(REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}_{noise_type}_{snr_tag}")


def _load_completed_names(noisy_csv_path: Path) -> set[str]:
    if not noisy_csv_path.exists():
        return set()
    df = pd.read_csv(noisy_csv_path)
    if "exp_name" not in df.columns:
        return set()
    return set(df["exp_name"].dropna().astype(str).tolist())


# ==============================================================================
# 3 CORE MODELS PER DATASET (Log-Mel, FDLP, Gated Fusion @ 60 epochs)
# ==============================================================================
RAVDESS_BASELINES = [
    dict(
        tag="mel_e60_do42_avgmax_ls005",
        mode="mel",
        clean_baseline_exp="ravdess_mel_e80_do42_avgmax_ls005_ch64-128-256-512_do0.42_pool-avg+max_ls0.05_norm1",
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=5e-4,
        dropout=0.42,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
    dict(
        tag="fdlp_e60_do35_avgmax_ls005",
        mode="fdlp",
        clean_baseline_exp="ravdess_fdlp_e80_do35_avgmax_ls005_ch64-128-256-512_do0.35_pool-avg+max_ls0.05_norm1",
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.35,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
    dict(
        tag="fusion_gated_e60_do40_avgmax_ls005",
        mode="fusion",
        fusion_type="gated",
        clean_baseline_exp=None,
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=5e-4,
        dropout=0.40,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
]

ESC50_BASELINES = [
    dict(
        tag="mel_e60_do35_avgmax_ls005",
        mode="mel",
        clean_baseline_exp="esc50_b36_mel_e60_lr1e-3_wd1e-4_do35_ls005_norm1",
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.35,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
    dict(
        tag="fdlp_e60_do40_avgmax_ls005",
        mode="fdlp",
        clean_baseline_exp="esc50_b36_fdlp_e80_lr1e-3_wd5e-4_do40_ls005_norm1",
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=5e-4,
        dropout=0.40,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
    dict(
        tag="fusion_gated_e60_do40_avgmax_ls005",
        mode="fusion",
        fusion_type="gated",
        clean_baseline_exp=None,
        channels=WIDE,
        epochs=60,
        lr=1e-3,
        weight_decay=5e-4,
        dropout=0.40,
        norm=True,
        pooling="avg+max",
        label_smoothing=0.05,
        specaug=False,
    ),
]


def build_noisy_queue(
    dataset_name: str,
    baselines: list[dict],
    noisy_log_csv: Path,
    noise_types: list[str] = NOISE_TYPES,
    snrs: list[int | float] = SNRS,
    nbands: int = NBANDS,
    include_matched: bool = INCLUDE_MATCHED_NOISY_TRAIN,
) -> list[dict]:
    completed = _load_completed_names(noisy_log_csv)
    clean_cache = _resolve_clean_cache(dataset_name, nbands)
    queue = []

    for noise_type in noise_types:
        for snr in snrs:
            noisy_cache = _noisy_cache_dir(dataset_name, noise_type, snr, nbands)
            snr_tag = f"{int(snr) if float(snr).is_integer() else snr}dB"

            for base in baselines:
                cfg_mismatch = dict(base)
                tag = cfg_mismatch.pop("tag")
                exp_mismatch = f"{dataset_name}_b{nbands}_{tag}_mismatch_{noise_type}_{snr_tag}"
                if exp_mismatch not in completed:
                    cfg_mismatch.update(
                        exp_name=exp_mismatch,
                        condition="clean_train_noisy_test",
                        noise_type=noise_type,
                        snr_db=snr,
                        nbands=nbands,
                        cache_dir=clean_cache,
                        test_cache_dir=noisy_cache,
                    )
                    queue.append(cfg_mismatch)

                if include_matched:
                    cfg_matched = dict(base)
                    cfg_matched.pop("tag")
                    exp_matched = f"{dataset_name}_b{nbands}_{tag}_matched_{noise_type}_{snr_tag}"
                    if exp_matched not in completed:
                        cfg_matched.update(
                            exp_name=exp_matched,
                            condition="noisy_train_test",
                            noise_type=noise_type,
                            snr_db=snr,
                            nbands=nbands,
                            cache_dir=noisy_cache,
                            test_cache_dir=None,
                        )
                        queue.append(cfg_matched)

    return queue


def prepare_noisy_caches(
    dataset_name: str,
    prep_rel_path: str,
    noise_types: list[str] = NOISE_TYPES,
    snrs: list[int | float] = SNRS,
    nbands: int = NBANDS,
):
    prep_script = REPO_ROOT / prep_rel_path
    clean_cache = Path(_resolve_clean_cache(dataset_name, nbands))
    if not ((clean_cache / "X_fdlp.npy").exists() and (clean_cache / "X_mel.npy").exists()):
        cmd_clean = [
            sys.executable,
            str(prep_script),
            "--nbands",
            str(nbands),
            "--cache-dir",
            str(clean_cache),
        ]
        print(f"[{dataset_name.upper()} CLEAN] Extracting base cache -> {clean_cache}", flush=True)
        subprocess.run(cmd_clean, cwd=str(REPO_ROOT), check=True)

    for noise_type in noise_types:
        for snr in snrs:
            cache_dir = Path(_noisy_cache_dir(dataset_name, noise_type, snr, nbands))
            if (cache_dir / "X_fdlp.npy").exists() and (cache_dir / "X_mel.npy").exists():
                print(
                    f"[{dataset_name.upper()} {noise_type}@{snr}dB] Cache already exists at {cache_dir}; skipping.",
                    flush=True,
                )
                continue

            cmd = [
                sys.executable,
                str(prep_script),
                "--nbands",
                str(nbands),
                "--noise-type",
                str(noise_type),
                "--snr-db",
                str(snr),
                "--cache-dir",
                str(cache_dir),
            ]
            print(f"[{dataset_name.upper()} {noise_type}@{snr}dB] Extracting features -> {cache_dir}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def execute_queue(label: str, runner, configs: list[dict]):
    total = len(configs)
    for i, cfg in enumerate(configs, 1):
        t0 = time.time()
        print(f"\n{'='*72}\n[{label} {i}/{total}] Starting: {cfg['exp_name']}\n{'='*72}", flush=True)
        try:
            runner(**cfg)
            dt = (time.time() - t0) / 60.0
            print(f"[{label} {i}/{total}] Finished {cfg['exp_name']} in {dt:.1f} min", flush=True)
        except Exception as exc:
            print(f"[{label} {i}/{total}] FAILED {cfg['exp_name']}: {exc}", flush=True)
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    suite_start = time.time()

    ravdess_queue = (
        build_noisy_queue(
            "ravdess",
            RAVDESS_BASELINES,
            REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech_noisy.csv",
        )
        if RUN_RAVDESS
        else []
    )
    esc50_queue = (
        build_noisy_queue(
            "esc50",
            ESC50_BASELINES,
            REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log_noisy.csv",
        )
        if RUN_ESC50
        else []
    )

    print(
        f"Queued noisy runs: {len(ravdess_queue)} RAVDESS + {len(esc50_queue)} ESC-50 "
        f"(total: {len(ravdess_queue) + len(esc50_queue)})",
        flush=True,
    )

    if ravdess_queue:
        prepare_noisy_caches("ravdess", "experiments/ravdess/prepare_features.py")
        execute_queue("RAVDESS Noisy", run_ravdess, ravdess_queue)

    if esc50_queue:
        prepare_noisy_caches("esc50", "experiments/esc50/prepare_features.py")
        execute_queue("ESC-50 Noisy", run_esc50, esc50_queue)

    total_runs = len(ravdess_queue) + len(esc50_queue)
    print(f"\nAll {total_runs} runs completed in {(time.time() - suite_start)/3600:.2f} hours.")