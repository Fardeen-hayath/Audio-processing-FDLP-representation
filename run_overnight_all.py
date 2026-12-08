import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path
import torch

from experiments.esc50.train_sweep import run_experiment as run_esc50
from experiments.ravdess.train_sweep import run_experiment as run_ravdess

REPO_ROOT = Path(__file__).resolve().parent
WIDE = (64, 128, 256, 512)
BAND_SWEEP = [24, 36, 48, 64]

ESC50_QUEUE = [
    # --- Phase 1: Transfer RAVDESS winners to ESC-50 ---
    dict(exp_name="esc50_fdlp_wide_e60_avgmax_ls005_norm0", mode="fdlp", channels=WIDE,
         epochs=60, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=False,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fdlp_wide_e60_avgmax_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=60, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fdlp_wide_e80_avgmax_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fdlp_wide_e80_do04_wd5e4_avgmax_ls010_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(exp_name="esc50_fdlp_wide_e100_do04_wd5e4_avgmax_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=100, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_mel_wide_e80_do04_wd5e4_avgmax_ls005_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fdlp_wide_e80_avgmax_mildspec_fmask2_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=True, freq_mask_max=2),

    # --- Phase 3A: ESC-50 Multi-Modal Fusion (Uncorrupted Wide Branches) ---
    dict(exp_name="esc50_fusion_gated_wide_e60_avgmax_ls005_do04_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=60, lr=1e-3, weight_decay=5e-4,
         dropout=0.40, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fusion_concat_wide_e60_avgmax_ls005_do04_norm1", mode="fusion",
         fusion_type="concat", channels=WIDE, epochs=60, lr=1e-3, weight_decay=5e-4,
         dropout=0.40, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="esc50_fusion_gated_wide_e80_avgmax_ls005_do045_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=80, lr=1e-3, weight_decay=5e-4,
         dropout=0.45, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
]

for _nbands in BAND_SWEEP:
    if _nbands == 36:
        continue
    _cache_dir = str(REPO_ROOT / "experiments" / "esc50" / f"cache_b{_nbands}")
    for _mode in ("fdlp", "mel"):
        ESC50_QUEUE.append(
            dict(
                exp_name=f"esc50_{_mode}_b{_nbands}_e80_do35_avgmax_ls005_norm1",
                mode=_mode,
                nbands=_nbands,
                cache_dir=_cache_dir,
                channels=WIDE,
                epochs=80,
                lr=1e-3,
                weight_decay=1e-4,
                dropout=0.35,
                norm=True,
                pooling="avg+max",
                label_smoothing=0.05,
                specaug=False,
            )
        )

RAVDESS_QUEUE = [
    # --- Phase 2: RAVDESS Peak Optimization ---
    dict(exp_name="ravdess_fdlp_e80_do42_wd5e4_avgmax_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="ravdess_fdlp_e80_do45_wd1e3_avgmax_ls010_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-3, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(exp_name="ravdess_fdlp_e100_do42_wd5e4_avgmax_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=100, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="ravdess_fdlp_e80_do42_wd5e4_avgmax_ls005_norm0", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=False,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="ravdess_mel_e80_do42_wd5e4_avgmax_ls010_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(exp_name="ravdess_mel_e100_do45_wd5e4_avgmax_ls005_norm1", mode="mel", channels=WIDE,
         epochs=100, lr=1e-3, weight_decay=5e-4, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),

    # --- Phase 3B: RAVDESS Multi-Modal Fusion ---
    dict(exp_name="ravdess_fusion_gated_wide_e80_avgmax_ls005_do042_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=80, lr=1e-3, weight_decay=5e-4,
         dropout=0.42, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(exp_name="ravdess_fusion_concat_wide_e80_avgmax_ls005_do042_norm1", mode="fusion",
         fusion_type="concat", channels=WIDE, epochs=80, lr=1e-3, weight_decay=5e-4,
         dropout=0.42, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
]

for _nbands in BAND_SWEEP:
    if _nbands == 36:
        continue
    _cache_dir = str(REPO_ROOT / "experiments" / "ravdess" / f"cache_b{_nbands}")
    for _mode in ("fdlp", "mel"):
        RAVDESS_QUEUE.append(
            dict(
                exp_name=f"ravdess_{_mode}_b{_nbands}_e80_do42_wd5e4_avgmax_ls005_norm1",
                mode=_mode,
                nbands=_nbands,
                cache_dir=_cache_dir,
                channels=WIDE,
                epochs=80,
                lr=1e-3,
                weight_decay=5e-4,
                dropout=0.42,
                norm=True,
                pooling="avg+max",
                label_smoothing=0.05,
                specaug=False,
            )
        )


def prepare_band_caches(dataset_name, prep_rel_path, bands=BAND_SWEEP):
    prep_script = REPO_ROOT / prep_rel_path
    for nbands in bands:
        if nbands == 36:
            continue
        cache_dir = REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}"
        if (cache_dir / "X_fdlp.npy").exists() and (cache_dir / "X_mel.npy").exists():
            print(f"[{dataset_name.upper()} nbands={nbands}] Cache already exists at {cache_dir}; skipping extraction.", flush=True)
            continue

        cmd = [
            sys.executable,
            str(prep_script),
            "--nbands",
            str(nbands),
            "--cache-dir",
            str(cache_dir),
        ]
        print(f"[{dataset_name.upper()} nbands={nbands}] Extracting features -> {cache_dir}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def execute_queue(label, runner, configs):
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
    prepare_band_caches("esc50", "experiments/esc50/prepare_features.py", BAND_SWEEP)
    execute_queue("ESC-50", run_esc50, ESC50_QUEUE)
    prepare_band_caches("ravdess", "experiments/ravdess/prepare_features.py", BAND_SWEEP)
    execute_queue("RAVDESS", run_ravdess, RAVDESS_QUEUE)
    print(f"\nAll {len(ESC50_QUEUE) + len(RAVDESS_QUEUE)} runs completed in {(time.time() - suite_start)/3600:.2f} hours.")