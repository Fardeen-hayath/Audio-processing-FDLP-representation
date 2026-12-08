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

# 5 band counts across coarse, baseline, and fine decompositions.
# Adjust (e.g., trim or add 80) depending on how many variations you keep.
BAND_SWEEP = [16, 24, 36, 48, 64]


def _band_cache_dir(dataset_name: str, nbands: int) -> str:
    return str(REPO_ROOT / "experiments" / dataset_name / f"cache_b{nbands}")


def _fmt_tag(val: float) -> str:
    return f"{val:.0e}".replace("+", "").replace("-0", "-")


# Rich hyperparameter variations for ESC-50.
# Every entry here will be executed across EVERY band in BAND_SWEEP.
ESC50_VARIATIONS = [
    # --- Core FDLP variations (epochs, lr, wd, dropout, norm, label_smoothing, specaug) ---
    dict(tag="fdlp_e60_lr1e-3_wd1e-4_do35_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=60, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e60_lr1e-3_wd1e-4_do35_ls005_norm0", mode="fdlp", channels=WIDE,
         epochs=60, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=False,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd1e-4_do35_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do40_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do40_ls010_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(tag="fdlp_e80_lr5e-4_wd5e-4_do40_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=5e-4, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr2e-3_wd1e-4_do35_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=2e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e100_lr1e-3_wd5e-4_do40_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=100, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd1e-4_do35_ls005_spec2_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=True, freq_mask_max=2),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do40_ls005_spec4_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=True, freq_mask_max=4),

    # --- Log-Mel variations ---
    dict(tag="mel_e60_lr1e-3_wd1e-4_do35_ls005_norm1", mode="mel", channels=WIDE,
         epochs=60, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="mel_e80_lr1e-3_wd5e-4_do40_ls005_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="mel_e80_lr1e-3_wd5e-4_do45_ls005_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="mel_e100_lr5e-4_wd5e-4_do45_ls005_norm1", mode="mel", channels=WIDE,
         epochs=100, lr=5e-4, weight_decay=5e-4, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),

    # --- Fusion variations (gated & concat) ---
    dict(tag="fusion_gated_e60_lr1e-3_wd5e-4_do40_ls005_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=60, lr=1e-3, weight_decay=5e-4,
         dropout=0.40, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fusion_concat_e60_lr1e-3_wd5e-4_do40_ls005_norm1", mode="fusion",
         fusion_type="concat", channels=WIDE, epochs=60, lr=1e-3, weight_decay=5e-4,
         dropout=0.40, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fusion_gated_e80_lr5e-4_wd5e-4_do45_ls005_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=80, lr=5e-4, weight_decay=5e-4,
         dropout=0.45, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
]

# Rich hyperparameter variations for RAVDESS.
# Every entry here will also be executed across EVERY band in BAND_SWEEP.
RAVDESS_VARIATIONS = [
    # --- FDLP variations ---
    dict(tag="fdlp_e80_lr1e-3_wd1e-4_do35_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd1e-4_do35_ls000_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
         pooling="avg+max", label_smoothing=0.0, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do42_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd1e-3_do45_ls010_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=1e-3, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(tag="fdlp_e80_lr5e-4_wd5e-4_do42_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=5e-4, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do42_ls005_norm0", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=False,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e100_lr1e-3_wd5e-4_do42_ls005_norm1", mode="fdlp", channels=WIDE,
         epochs=100, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fdlp_e80_lr1e-3_wd5e-4_do42_ls005_spec2_norm1", mode="fdlp", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=True, freq_mask_max=2),

    # --- Log-Mel variations ---
    dict(tag="mel_e80_lr1e-3_wd5e-4_do45_ls005_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="mel_e80_lr1e-3_wd5e-4_do42_ls010_norm1", mode="mel", channels=WIDE,
         epochs=80, lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
         pooling="avg+max", label_smoothing=0.10, specaug=False),
    dict(tag="mel_e100_lr5e-4_wd5e-4_do45_ls005_norm1", mode="mel", channels=WIDE,
         epochs=100, lr=5e-4, weight_decay=5e-4, dropout=0.45, norm=True,
         pooling="avg+max", label_smoothing=0.05, specaug=False),

    # --- Fusion variations ---
    dict(tag="fusion_gated_e80_lr1e-3_wd5e-4_do42_ls005_norm1", mode="fusion",
         fusion_type="gated", channels=WIDE, epochs=80, lr=1e-3, weight_decay=5e-4,
         dropout=0.42, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
    dict(tag="fusion_concat_e80_lr1e-3_wd5e-4_do42_ls005_norm1", mode="fusion",
         fusion_type="concat", channels=WIDE, epochs=80, lr=1e-3, weight_decay=5e-4,
         dropout=0.42, norm=True, pooling="avg+max", label_smoothing=0.05, specaug=False),
]


def expand_variations_across_bands(dataset_name: str, variations: list[dict], bands: list[int]) -> list[dict]:
    """Runs every hyperparameter variation in `variations` on every `nbands` in `bands`."""
    queue = []
    for nbands in bands:
        cache_dir = _band_cache_dir(dataset_name, nbands)
        for var in variations:
            cfg = dict(var)
            tag = cfg.pop("tag")
            cfg["nbands"] = nbands
            cfg["cache_dir"] = cache_dir
            cfg["exp_name"] = f"{dataset_name}_b{nbands}_{tag}"
            queue.append(cfg)
    return queue


ESC50_QUEUE = expand_variations_across_bands("esc50", ESC50_VARIATIONS, BAND_SWEEP)
RAVDESS_QUEUE = expand_variations_across_bands("ravdess", RAVDESS_VARIATIONS, BAND_SWEEP)


def prepare_band_caches(dataset_name, prep_rel_path, bands=BAND_SWEEP):
    prep_script = REPO_ROOT / prep_rel_path
    for nbands in bands:
        cache_dir = Path(_band_cache_dir(dataset_name, nbands))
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
    print(f"Queued runs: {len(ESC50_QUEUE)} ESC-50 + {len(RAVDESS_QUEUE)} RAVDESS = {len(ESC50_QUEUE) + len(RAVDESS_QUEUE)} total across bands {BAND_SWEEP}", flush=True)
    prepare_band_caches("esc50", "experiments/esc50/prepare_features.py", BAND_SWEEP)
    execute_queue("ESC-50", run_esc50, ESC50_QUEUE)
    prepare_band_caches("ravdess", "experiments/ravdess/prepare_features.py", BAND_SWEEP)
    execute_queue("RAVDESS", run_ravdess, RAVDESS_QUEUE)
    print(f"\nAll {len(ESC50_QUEUE) + len(RAVDESS_QUEUE)} runs completed in {(time.time() - suite_start)/3600:.2f} hours.")