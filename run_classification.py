"""Configurable CLI and JSON-sweep runner for FDLP / Log-Mel classification benchmarks."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.esc50.train_sweep import run_experiment as run_esc50  # noqa: E402
from experiments.ravdess.train_sweep import run_experiment as run_ravdess  # noqa: E402
from experiments.urbansound8k.train_sweep import run_experiment as run_us8k  # noqa: E402

DATASET_META: dict[str, dict[str, Any]] = {
    "esc50": {
        "label": "ESC-50",
        "prep_script": REPO_ROOT / "experiments" / "esc50" / "prepare_features.py",
        "runner": run_esc50,
        "results_dir": REPO_ROOT / "experiments" / "esc50" / "results",
        "log_csv": "experiment_log.csv",
        "default_batch_size": 32,
        "default_weight_decay": 1e-4,
        "default_dropout": 0.35,
    },
    "ravdess": {
        "label": "RAVDESS",
        "prep_script": REPO_ROOT / "experiments" / "ravdess" / "prepare_features.py",
        "runner": run_ravdess,
        "results_dir": REPO_ROOT / "experiments" / "ravdess" / "results",
        "log_csv": "experiment_log_speech.csv",
        "default_batch_size": 32,
        "default_weight_decay": 1e-4,
        "default_dropout": 0.35,
    },
    "urbansound8k": {
        "label": "UrbanSound8K",
        "prep_script": REPO_ROOT / "experiments" / "urbansound8k" / "prepare_features.py",
        "runner": run_us8k,
        "results_dir": REPO_ROOT / "experiments" / "urbansound8k" / "results",
        "log_csv": "experiment_log_us8k.csv",
        "default_batch_size": 64,
        "default_weight_decay": 5e-4,
        "default_dropout": 0.40,
    },
}


def _parse_norm(value: Any) -> bool | str:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    if lowered == "per_band":
        return "per_band"
    raise argparse.ArgumentTypeError(
        f"Invalid --norm value {value!r}; expected true, false, or per_band."
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FDLP/Log-Mel classification sweeps via CLI flags or a JSON config file."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON sweep file (see configs/example_sweep.json).",
    )
    # Scope
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("esc50", "ravdess", "urbansound8k"),
        default=["esc50", "ravdess"],
        help="Datasets to run when --config is not provided (default: esc50 ravdess).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("fdlp", "fdlp_nonorm", "mel", "fusion"),
        default=["fdlp", "mel"],
        help="Feature modes to evaluate (default: fdlp mel).",
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        choices=("cnn2d", "bigru"),
        default=["cnn2d"],
        help="Model architectures to evaluate (default: cnn2d).",
    )
    parser.add_argument(
        "--nbands",
        nargs="+",
        type=int,
        default=[36],
        help="Sub-band counts to extract and run (default: 36).",
    )
    parser.add_argument(
        "--fusion-type",
        choices=("gated", "concat"),
        default="gated",
        help="Fusion type when 'fusion' is used (default: gated).",
    )

    # Feature extraction options
    parser.add_argument("--workers", type=int, default=None, help="CPU workers for prepare_features.py.")
    parser.add_argument("--ar-solver", choices=("normal_eq", "lstsq"), default="normal_eq")
    parser.add_argument("--noise-type", choices=("clean", "white", "pink"), default="clean")
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument("--reverb-rt60", type=float, default=None)
    parser.add_argument("--channel", choices=("clean", "telephone"), default="clean")
    parser.add_argument("--noise-comp", choices=("none", "floor_sub"), default="none")
    parser.add_argument("--seed", type=int, default=42)

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--channels", nargs="+", type=int, default=[64, 128, 256, 512])
    parser.add_argument("--gru-hidden", type=int, default=128)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--pooling", choices=("avg", "max", "avg+max"), default="avg+max")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--norm", type=_parse_norm, default=True)
    parser.add_argument("--specaug", action="store_true")
    parser.add_argument("--freq-mask-max", type=int, default=4)
    parser.add_argument("--patience", type=int, default=None)

    # Execution control
    parser.add_argument("--skip-prep", action="store_true", help="Skip feature extraction (fail if cache missing).")
    parser.add_argument("--skip-completed", action="store_true", help="Skip exp_names already in the log CSV.")
    parser.add_argument("--no-checkpoints", action="store_true", help="Do not save fold model checkpoints.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing.")
    return parser.parse_args(argv)


def _cache_dir_for(
    dataset: str,
    nbands: int,
    noise_type: str = "clean",
    snr_db: float | None = None,
    reverb_rt60: float | None = None,
    channel: str = "clean",
    noise_comp: str = "none",
) -> Path:
    parts = [f"cache_b{nbands}"]
    if noise_type != "clean":
        snr_tag = f"{int(snr_db) if snr_db is not None and float(snr_db).is_integer() else snr_db}dB"
        parts.append(f"{noise_type}_{snr_tag}")
    if reverb_rt60:
        parts.append(f"rt60_{reverb_rt60}s")
    if channel != "clean":
        parts.append(channel)
    if noise_comp != "none":
        parts.append(f"comp_{noise_comp}")
    return REPO_ROOT / "experiments" / dataset / "_".join(parts)


def ensure_cache(
    dataset: str,
    nbands: int,
    cache_dir: Path,
    needed_modes: set[str],
    extract_cfg: dict[str, Any],
    skip_prep: bool,
) -> None:
    required = ["X_fdlp.npy", "y.npy", "folds.npy"]
    if any(m in needed_modes for m in ("mel", "fusion")):
        required.append("X_mel.npy")
    if "fdlp_nonorm" in needed_modes and dataset == "urbansound8k":
        required.append("X_fdlp_nonorm.npy")

    if all((cache_dir / name).is_file() for name in required):
        print(f"[{DATASET_META[dataset]['label']} b={nbands}] Using existing cache: {cache_dir}", flush=True)
        return

    if skip_prep:
        raise FileNotFoundError(f"Missing cache under {cache_dir} and --skip-prep was set.")

    cmd = [
        sys.executable,
        "-u",
        str(DATASET_META[dataset]["prep_script"]),
        "--cache-dir",
        str(cache_dir),
        "--nbands",
        str(nbands),
        "--ar-solver",
        str(extract_cfg["ar_solver"]),
        "--noise-type",
        str(extract_cfg["noise_type"]),
        "--channel",
        str(extract_cfg["channel"]),
        "--noise-comp",
        str(extract_cfg["noise_comp"]),
        "--seed",
        str(extract_cfg["seed"]),
    ]
    if extract_cfg.get("workers") is not None:
        cmd.extend(["--workers", str(extract_cfg["workers"])])
    if extract_cfg.get("snr_db") is not None:
        cmd.extend(["--snr-db", str(extract_cfg["snr_db"])])
    if extract_cfg.get("reverb_rt60") is not None:
        cmd.extend(["--reverb-rt60", str(extract_cfg["reverb_rt60"])])
    if "mel" not in needed_modes and "fusion" not in needed_modes:
        cmd.append("--fdlp-only")

    print(f"[{DATASET_META[dataset]['label']} b={nbands}] Extracting features -> {cache_dir}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _completed_exps(log_csv: Path) -> set[str]:
    if not log_csv.is_file() or log_csv.stat().st_size == 0:
        return set()
    try:
        df = pd.read_csv(log_csv)
    except pd.errors.EmptyDataError:
        return set()
    return set(df["exp_name"].dropna().astype(str)) if "exp_name" in df.columns else set()


def _make_job(
    dataset: str,
    spec: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    meta = DATASET_META[dataset]
    mode = spec.get("mode", "fdlp")
    arch = spec.get("arch", "cnn2d")
    nbands = int(spec.get("nbands", 36))

    if mode == "fdlp_nonorm" and dataset != "urbansound8k":
        print(f"[SKIP] mode='fdlp_nonorm' is only supported on urbansound8k (skipping {dataset}).")
        return None
    if mode == "fusion" and arch != "cnn2d":
        print(f"[SKIP] mode='fusion' is only supported with arch='cnn2d' (skipping {arch}).")
        return None

    extract_cfg = {
        "ar_solver": spec.get("ar_solver", args.ar_solver),
        "noise_type": spec.get("noise_type", args.noise_type),
        "snr_db": spec.get("snr_db", args.snr_db),
        "reverb_rt60": spec.get("reverb_rt60", args.reverb_rt60),
        "channel": spec.get("channel", args.channel),
        "noise_comp": spec.get("noise_comp", args.noise_comp),
        "seed": spec.get("seed", args.seed),
        "workers": spec.get("workers", args.workers),
    }
    if extract_cfg["noise_type"] != "clean" and extract_cfg["snr_db"] is None:
        raise ValueError(f"snr_db is required for dataset={dataset}, mode={mode} when noise_type != 'clean'.")

    cache_dir = (
        Path(spec["cache_dir"])
        if spec.get("cache_dir")
        else _cache_dir_for(
            dataset,
            nbands,
            noise_type=extract_cfg["noise_type"],
            snr_db=extract_cfg["snr_db"],
            reverb_rt60=extract_cfg["reverb_rt60"],
            channel=extract_cfg["channel"],
            noise_comp=extract_cfg["noise_comp"],
        )
    )

    epochs = int(spec.get("epochs", args.epochs))
    batch_size = int(spec.get("batch_size", args.batch_size if args.batch_size is not None else meta["default_batch_size"]))
    lr = float(spec.get("lr", args.lr))
    weight_decay = float(spec.get("weight_decay", args.weight_decay if args.weight_decay is not None else meta["default_weight_decay"]))
    dropout = float(spec.get("dropout", args.dropout if args.dropout is not None else meta["default_dropout"]))
    channels = tuple(spec.get("channels", args.channels))
    gru_hidden = int(spec.get("gru_hidden", args.gru_hidden))
    gru_layers = int(spec.get("gru_layers", args.gru_layers))
    pooling = str(spec.get("pooling", args.pooling))
    label_smoothing = float(spec.get("label_smoothing", args.label_smoothing))
    norm = _parse_norm(spec.get("norm", args.norm))
    specaug = bool(spec.get("specaug", args.specaug))
    freq_mask_max = int(spec.get("freq_mask_max", args.freq_mask_max))
    fusion_type = str(spec.get("fusion_type", args.fusion_type))
    patience = spec.get("patience", args.patience)
    save_checkpoints = bool(spec.get("save_checkpoints", not args.no_checkpoints))

    norm_tag = norm if isinstance(norm, str) else int(norm)
    tag = spec.get("tag")
    exp_name = spec.get("exp_name") or (
        f"{dataset}_b{nbands}_{tag}"
        if tag
        else f"{dataset}_b{nbands}_{mode}_{arch}_e{epochs}_lr{lr}_do{dropout}_ls{label_smoothing}_norm{norm_tag}"
    )
    if not spec.get("exp_name") and extract_cfg["noise_type"] != "clean":
        exp_name += f"_{extract_cfg['noise_type']}_{extract_cfg['snr_db']}dB"

    kwargs: dict[str, Any] = {
        "exp_name": exp_name,
        "mode": mode,
        "arch": arch,
        "nbands": nbands,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "channels": channels,
        "gru_hidden": gru_hidden,
        "gru_layers": gru_layers,
        "dropout": dropout,
        "pooling": pooling,
        "label_smoothing": label_smoothing,
        "norm": norm,
        "specaug": specaug,
        "freq_mask_max": freq_mask_max,
        "cache_dir": str(cache_dir),
        "save_checkpoints": save_checkpoints,
    }
    if mode == "fusion":
        kwargs["fusion_type"] = fusion_type
    if patience is not None:
        kwargs["patience"] = int(patience)

    return dataset, kwargs, extract_cfg


def load_jobs_from_config(config_path: Path, args: argparse.Namespace) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "runs" not in data:
        raise ValueError(f"Config {config_path} must be a JSON object with a 'runs' list.")

    defaults = dict(data.get("defaults", {}))
    default_datasets = data.get("datasets") or defaults.get("datasets") or args.datasets
    default_bands = data.get("nbands")

    jobs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for raw_run in data["runs"]:
        merged = dict(defaults)
        merged.update(raw_run)

        run_datasets = (
            [merged["dataset"]]
            if "dataset" in merged
            else list(merged.get("datasets", default_datasets))
        )
        run_bands = (
            [merged["nbands"]]
            if "nbands" in merged and not isinstance(merged["nbands"], list)
            else list(merged.get("nbands", default_bands if default_bands is not None else args.nbands))
        )

        for ds in run_datasets:
            if ds not in DATASET_META:
                raise ValueError(f"Unknown dataset {ds!r} in {config_path}")
            for nb in run_bands:
                spec = dict(merged)
                spec["nbands"] = nb
                job = _make_job(ds, spec, args)
                if job is not None:
                    jobs.append(job)
    return jobs


def build_jobs_from_cli(args: argparse.Namespace) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for ds in args.datasets:
        for nb in args.nbands:
            for mode in args.modes:
                for arch in args.archs:
                    job = _make_job(ds, {"nbands": nb, "mode": mode, "arch": arch}, args)
                    if job is not None:
                        jobs.append(job)
    return jobs


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.config is not None:
        all_jobs = load_jobs_from_config(args.config.expanduser().resolve(), args)
    else:
        all_jobs = build_jobs_from_cli(args)

    if not all_jobs:
        print("No valid jobs queued.")
        return

    if not args.dry_run and not torch.cuda.is_available():
        raise RuntimeError(
            "run_classification.py requires a CUDA-enabled PyTorch install and GPU. "
            "Use --dry-run to preview jobs on CPU."
        )

    print(f"Queued {len(all_jobs)} run(s).", flush=True)
    if args.dry_run:
        for idx, (ds, job, _) in enumerate(all_jobs, 1):
            print(
                f"  [{idx}/{len(all_jobs)}] {ds}: {job['exp_name']} | "
                f"mode={job['mode']} arch={job['arch']} e={job['epochs']} "
                f"lr={job['lr']} do={job['dropout']} wd={job['weight_decay']} "
                f"norm={job['norm']} specaug={job['specaug']} | cache={job['cache_dir']}"
            )
        return

    # Group cache requirements per (dataset, cache_dir) so extraction runs once per cache
    cache_reqs: dict[tuple[str, str], tuple[int, set[str], dict[str, Any]]] = {}
    for ds, job, extract_cfg in all_jobs:
        key = (ds, job["cache_dir"])
        if key not in cache_reqs:
            cache_reqs[key] = (job["nbands"], {job["mode"]}, extract_cfg)
        else:
            cache_reqs[key][1].add(job["mode"])

    start = time.time()
    for (ds, cache_str), (nbands, needed_modes, extract_cfg) in cache_reqs.items():
        ensure_cache(ds, nbands, Path(cache_str), needed_modes, extract_cfg, args.skip_prep)

    completed_by_ds = {
        ds: (_completed_exps(meta["results_dir"] / meta["log_csv"]) if args.skip_completed else set())
        for ds, meta in DATASET_META.items()
    }

    for idx, (ds, job, _) in enumerate(all_jobs, 1):
        meta = DATASET_META[ds]
        if job["exp_name"] in completed_by_ds[ds]:
            print(f"[{meta['label']} {idx}/{len(all_jobs)}] Skipping completed: {job['exp_name']}", flush=True)
            continue

        print(f"\n{'=' * 72}\n[{meta['label']} {idx}/{len(all_jobs)}] Starting: {job['exp_name']}\n{'=' * 72}", flush=True)
        t0 = time.time()
        try:
            meta["runner"](**job)
            print(f"[{meta['label']} {idx}/{len(all_jobs)}] Finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as exc:
            print(f"[{meta['label']} {idx}/{len(all_jobs)}] FAILED {job['exp_name']}: {exc}", flush=True)
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\nCompleted queue in {(time.time() - start) / 3600:.2f} hours.")


if __name__ == "__main__":
    main()