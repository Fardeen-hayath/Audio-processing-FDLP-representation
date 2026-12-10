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
NBANDS = 36

# ==============================================================================
# DEGRADATION SCENARIOS TO TEST (~1.5–2 HOURS TOTAL)
# ==============================================================================
# Format: (scenario_tag, noise_type, snr_db, reverb_rt60, channel, noise_comp, modes_filter)
SCENARIOS = [
    # 1. Finish any unlogged ESC-50 10 dB white-noise runs (skipped if already in CSV)
    ("white_10dB", "white", 10, None, "clean", "none", None),
    # 2. Reverberation (RT60 = 0.6s): tests FDLP gain normalization (G = 1) vs. Log-Mel
    ("reverb_rt60_0.6s", "clean", None, 0.6, "clean", "none", None),
    # 3. Additive 10 dB white noise + sub-band envelope noise-floor compensation (Prop. vs V4)
    ("white_10dB_comp", "white", 10, None, "clean", "floor_sub", ("fdlp",)),
]


def _resolve_clean_cache(dataset_name: str, nbands: int = NBANDS) -> str:
    band_cache = REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}"
    if (band_cache / "X_fdlp.npy").exists() and (band_cache / "X_mel.npy").exists():
        return str(band_cache)
    return str(REPO_ROOT / "experiments" / dataset_name / "cache")


def _scenario_cache_dir(dataset_name: str, scenario_tag: str, nbands: int = NBANDS) -> str:
    return str(REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}_{scenario_tag}")


def _load_completed_names(noisy_csv_path: Path) -> set[str]:
    if not noisy_csv_path.exists() or noisy_csv_path.stat().st_size == 0:
        return set()
    try:
        df = pd.read_csv(noisy_csv_path)
    except pd.errors.EmptyDataError:
        return set()
    if "exp_name" not in df.columns:
        return set()
    return set(df["exp_name"].dropna().astype(str).tolist())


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


def build_queue(dataset_name: str, baselines: list[dict], log_csv: Path) -> list[dict]:
    completed = _load_completed_names(log_csv)
    clean_cache = _resolve_clean_cache(dataset_name, NBANDS)
    queue = []

    for scenario_tag, noise_type, snr_db, reverb_rt60, channel, noise_comp, modes_filter in SCENARIOS:
        test_cache = _scenario_cache_dir(dataset_name, scenario_tag, NBANDS)
        logged_noise_type = (
            f"reverb_rt60_{reverb_rt60}s"
            if reverb_rt60
            else (f"{noise_type}_{noise_comp}" if noise_comp != "none" else noise_type)
        )

        for base in baselines:
            if modes_filter is not None and base["mode"] not in modes_filter:
                continue
            cfg = dict(base)
            tag = cfg.pop("tag")
            exp_name = f"{dataset_name}_b{NBANDS}_{tag}_mismatch_{scenario_tag}"
            if exp_name in completed:
                continue

            # For noise-compensated FDLP, use per-band test normalization to eliminate DC floor shift
            if noise_comp != "none":
                cfg["norm"] = "per_band"

            cfg.update(
                exp_name=exp_name,
                condition="clean_train_noisy_test",
                noise_type=logged_noise_type,
                snr_db=snr_db,
                nbands=NBANDS,
                cache_dir=clean_cache,
                test_cache_dir=test_cache,
            )
            queue.append(cfg)
    return queue


def prepare_scenario_caches(dataset_name: str, prep_rel_path: str):
    prep_script = REPO_ROOT / prep_rel_path
    clean_cache = Path(_resolve_clean_cache(dataset_name, NBANDS))
    if not ((clean_cache / "X_fdlp.npy").exists() and (clean_cache / "X_mel.npy").exists()):
        subprocess.run(
            [sys.executable, str(prep_script), "--nbands", str(NBANDS), "--cache-dir", str(clean_cache)],
            cwd=str(REPO_ROOT),
            check=True,
        )

    for scenario_tag, noise_type, snr_db, reverb_rt60, channel, noise_comp, _ in SCENARIOS:
        cache_dir = Path(_scenario_cache_dir(dataset_name, scenario_tag, NBANDS))
        if (cache_dir / "X_fdlp.npy").exists() and (cache_dir / "X_mel.npy").exists():
            print(f"[{dataset_name.upper()} {scenario_tag}] Cache exists at {cache_dir}; skipping.", flush=True)
            continue

        cmd = [
            sys.executable,
            str(prep_script),
            "--nbands",
            str(NBANDS),
            "--noise-type",
            str(noise_type),
            "--channel",
            str(channel),
            "--noise-comp",
            str(noise_comp),
            "--cache-dir",
            str(cache_dir),
        ]
        if snr_db is not None:
            cmd.extend(["--snr-db", str(snr_db)])
        if reverb_rt60 is not None:
            cmd.extend(["--reverb-rt60", str(reverb_rt60)])

        print(f"[{dataset_name.upper()} {scenario_tag}] Extracting features -> {cache_dir}", flush=True)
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
    ravdess_queue = build_queue(
        "ravdess",
        RAVDESS_BASELINES,
        REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech_noisy.csv",
    )
    esc50_queue = build_queue(
        "esc50",
        ESC50_BASELINES,
        REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log_noisy.csv",
    )

    print(
        f"Queued runs: {len(ravdess_queue)} RAVDESS + {len(esc50_queue)} ESC-50 "
        f"(total: {len(ravdess_queue) + len(esc50_queue)})",
        flush=True,
    )

    if ravdess_queue:
        prepare_scenario_caches("ravdess", "experiments/ravdess/prepare_features.py")
        execute_queue("RAVDESS", run_ravdess, ravdess_queue)

    if esc50_queue:
        prepare_scenario_caches("esc50", "experiments/esc50/prepare_features.py")
        execute_queue("ESC-50", run_esc50, esc50_queue)

    total_runs = len(ravdess_queue) + len(esc50_queue)
    print(f"\nAll {total_runs} runs completed in {(time.time() - suite_start)/3600:.2f} hours.")