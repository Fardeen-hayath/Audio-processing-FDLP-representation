"""5-fold speaker-disjoint benchmark sweep for RAVDESS (Log-Mel, FDLP, Fusion, Clean/Noisy)."""

import argparse
import gc
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import torch
import torch.nn as nn
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE = os.path.join(SCRIPT_DIR, "cache_b36")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech.csv")
LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech.json")
LOG_NOISY_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.csv")
LOG_NOISY_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.json")

REP_LABELS = {
    ("mel", "cnn2d"): "Log-Mel (2D CNN)",
    ("fdlp", "cnn2d"): "FDLP (2D CNN)",
    ("fusion", "cnn2d"): "Log-Mel + FDLP Fusion (2D CNN)",
    ("mel", "bigru"): "Log-Mel (BiGRU+Attn)",
    ("fdlp", "bigru"): "FDLP (BiGRU+Attn)",
    ("fusion", "bigru"): "Log-Mel + FDLP Fusion (BiGRU+Attn)",
}

LOG_COLUMNS = [
    "dataset", "condition", "noise_type", "snr_db", "exp_name", "representation",
    "arch", "mode", "fusion_type", "nbands", "mean_acc", "std_acc",
    "acc_delta_vs_clean", "mean_f1", "oof_acc", "oof_f1", "mean_train_acc",
    "elapsed_sec", "fold_accs", "fold_f1s", "epochs", "batch_size", "lr",
    "weight_decay", "channels", "gru_hidden", "dropout", "pooling",
    "label_smoothing", "norm", "specaug", "cache_dir", "test_cache_dir",
    "clean_baseline_exp",
]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset_meta(cache_dir: str = DEFAULT_CACHE):
    y_path = os.path.join(cache_dir, "y.npy")
    folds_path = os.path.join(cache_dir, "folds.npy")
    if not (os.path.exists(y_path) and os.path.exists(folds_path)):
        raise FileNotFoundError(
            f"RAVDESS label/fold cache missing under {cache_dir}. Run "
            "`python experiments/ravdess/prepare_features.py --audio-dir "
            "experiments/ravdess/data/raw_wavs` first."
        )
    y_arr = np.load(y_path, mmap_mode="r")
    folds_arr = np.load(folds_path, mmap_mode="r")
    y_sub = np.asarray(y_arr, dtype=np.int64)
    folds_sub = np.asarray(folds_arr, dtype=np.int64)
    valid_idx = np.arange(len(y_sub))
    return valid_idx, y_sub, folds_sub, int(np.max(y_sub)) + 1


def _to_nchw(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        return a[:, np.newaxis, :, :]
    if a.ndim == 4:
        return a
    raise ValueError(f"Expected 3D or 4D array, got {a.shape}")


def standardize_fold_pair(x_tr: np.ndarray, x_te: np.ndarray, mode: str | bool = True):
    if mode is False or mode == "none":
        return x_tr.astype(np.float32, copy=False), x_te.astype(np.float32, copy=False)
    if mode == "per_band":
        mean = x_tr.mean(axis=(0, 3), keepdims=True)
        std = x_tr.std(axis=(0, 3), keepdims=True) + 1e-6
    else:
        mean = x_tr.mean()
        std = x_tr.std() + 1e-6
    return (
        np.clip((x_tr - mean) / std, -10.0, 10.0).astype(np.float32, copy=False),
        np.clip((x_te - mean) / std, -10.0, 10.0).astype(np.float32, copy=False),
    )


def spec_augment_batch(bx: torch.Tensor, freq_mask_max: int = 4, time_mask_max: int = 24) -> torch.Tensor:
    b, _, f_dim, t_dim = bx.shape
    out = bx.clone()
    for i in range(b):
        if freq_mask_max > 0 and f_dim > freq_mask_max:
            fw = int(torch.randint(0, freq_mask_max + 1, (1,), device=bx.device).item())
            f0 = int(torch.randint(0, max(1, f_dim - fw + 1), (1,), device=bx.device).item())
            out[i, :, f0 : f0 + fw, :] = 0.0
        if time_mask_max > 0 and t_dim > time_mask_max:
            tw = int(torch.randint(0, time_mask_max + 1, (1,), device=bx.device).item())
            t0 = int(torch.randint(0, max(1, t_dim - tw + 1), (1,), device=bx.device).item())
            out[i, :, :, t0 : t0 + tw] = 0.0
    return out


class ConvBackbone(nn.Module):
    def __init__(self, in_channels: int, channels=(64, 128, 256, 512), pooling: str = "avg+max"):
        super().__init__()
        if pooling not in {"avg", "max", "avg+max"}:
            raise ValueError(f"Unsupported pooling mode: {pooling!r}")
        layers = []
        prev_c = in_channels
        for idx, c in enumerate(channels):
            layers.extend([
                nn.Conv2d(prev_c, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            ])
            if idx < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            prev_c = c
        self.net = nn.Sequential(*layers)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1)) if "avg" in pooling else None
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1)) if "max" in pooling else None
        self.out_dim = prev_c * 2 if pooling == "avg+max" else prev_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        parts = []
        if self.avg_pool is not None:
            parts.append(self.avg_pool(feat).flatten(1))
        if self.max_pool is not None:
            parts.append(self.max_pool(feat).flatten(1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class TunableCNN2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels=(64, 128, 256, 512),
        dropout: float = 0.40,
        pooling: str = "avg+max",
    ):
        super().__init__()
        self.backbone = ConvBackbone(in_channels, channels=channels, pooling=pooling)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class FusionCNN2D(nn.Module):
    def __init__(
        self,
        num_classes: int,
        fusion_type: str = "gated",
        channels=(64, 128, 256, 512),
        dropout: float = 0.40,
        pooling: str = "avg+max",
    ):
        super().__init__()
        if fusion_type not in {"gated", "concat"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")
        self.mel_branch = ConvBackbone(1, channels=channels, pooling=pooling)
        self.fdlp_branch = ConvBackbone(1, channels=channels, pooling=pooling)
        dim = self.mel_branch.out_dim
        self.fusion_type = fusion_type

        if fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.Sigmoid(),
            )
            head_in = dim
        else:
            head_in = dim * 2

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_mel = self.mel_branch(x[:, 0:1])
        h_fdlp = self.fdlp_branch(x[:, 1:2])
        if self.fusion_type == "gated":
            alpha = self.gate(torch.cat([h_mel, h_fdlp], dim=1))
            fused = alpha * h_mel + (1.0 - alpha) * h_fdlp
        else:
            fused = torch.cat([h_mel, h_fdlp], dim=1)
        return self.head(fused)


class TunableBiGRU(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(gru_hidden * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape
        seq = x.reshape(b, c * f, t).transpose(1, 2)
        out, _ = self.gru(seq)
        weights = torch.softmax(self.attn(out), dim=1)
        pooled = (out * weights).sum(dim=1)
        return self.head(pooled)


def lookup_clean_baseline_acc(clean_exp_name: str | None, mode: str, clean_csv: str | None = None) -> float | None:
    clean_csv = LOG_CSV if clean_csv is None else clean_csv
    if not clean_exp_name or not os.path.exists(clean_csv):
        return None
    df = pd.read_csv(clean_csv)
    if "exp_name" not in df.columns or "mean_acc" not in df.columns:
        return None
    match = df[(df["exp_name"] == clean_exp_name) & (df["mode"] == mode)] if "mode" in df.columns else df[df["exp_name"] == clean_exp_name]
    if match.empty:
        return None
    return float(match.iloc[-1]["mean_acc"])


def append_records(new_recs: list[dict], log_csv: str = LOG_CSV, log_json: str = LOG_JSON) -> pd.DataFrame:
    os.makedirs(os.path.dirname(os.path.abspath(log_csv)), exist_ok=True)
    existing = []
    if os.path.exists(log_json) and os.path.getsize(log_json) > 0:
        with open(log_json, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing = [{key: rec.get(key) for key in LOG_COLUMNS} for rec in existing]
    existing.extend({key: rec.get(key) for key in LOG_COLUMNS} for rec in new_recs)
    with open(log_json, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    df = pd.DataFrame(existing)
    df.to_csv(log_csv, index=False)
    return df


def run_one_fold(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    desc: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    use_specaug: bool,
    freq_mask_max: int,
    time_mask_max: int,
    label_smoothing: float,
    device: torch.device,
    patience: int | None = None,
    min_delta: float = 0.0,
):
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

    n_train = X_tr.shape[0]
    n_test = X_te.shape[0]
    best_acc = -float("inf")
    best_f1 = 0.0
    best_train_acc = 0.0
    best_preds = None
    best_state = None
    epochs_no_improve = 0

    pbar = tqdm(range(epochs), desc=desc, leave=True, file=sys.stdout, mininterval=1.0)
    for _ in pbar:
        model.train()
        perm = torch.randperm(n_train, device=device)
        train_correct = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = X_tr[idx]
            by = y_tr[idx]
            if use_specaug:
                bx = spec_augment_batch(bx, freq_mask_max=freq_mask_max, time_mask_max=time_mask_max)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(bx)
                loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_correct += int((logits.argmax(dim=1) == by).sum().item())

        scheduler.step()
        train_acc = 100.0 * train_correct / max(n_train, 1)

        model.eval()
        preds_list = []
        with torch.no_grad():
            for start in range(0, n_test, batch_size):
                bx_te = X_te[start : start + batch_size]
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    preds_list.append(model(bx_te).argmax(dim=1).cpu().numpy())

        y_pred = np.concatenate(preds_list)
        y_true = y_te.cpu().numpy()
        val_acc = 100.0 * float(np.mean(y_pred == y_true))
        val_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        if val_acc > best_acc + min_delta:
            best_acc = val_acc
            best_f1 = val_f1
            best_train_acc = train_acc
            best_preds = y_pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        pbar.set_postfix(tr=f"{train_acc:.1f}%", val=f"{val_acc:.1f}%", best=f"{best_acc:.1f}%", wait=epochs_no_improve)
        if patience is not None and epochs_no_improve >= patience:
            pbar.close()
            break

    return best_acc, best_f1, best_train_acc, best_preds, best_state


def run_experiment(
    exp_name: str,
    mode: str = "fdlp",
    arch: str = "cnn2d",
    fusion_type: str = "gated",
    gru_hidden: int = 128,
    gru_layers: int = 2,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    channels=(64, 128, 256, 512),
    dropout: float = 0.40,
    pooling: str = "avg+max",
    label_smoothing: float = 0.05,
    norm: str | bool = True,
    specaug: bool = False,
    freq_mask_max: int = 4,
    time_mask_max: int = 24,
    cache_dir: str = DEFAULT_CACHE,
    test_cache_dir: str | None = None,
    condition: str = "clean",
    noise_type: str | None = None,
    snr_db: float | None = None,
    clean_baseline_exp: str | None = None,
    log_csv: str | None = None,
    log_json: str | None = None,
    patience: int | None = None,
    min_delta: float = 0.0,
    save_checkpoints: bool = True,
    seed: int = 42,
):
    if mode not in ("mel", "fdlp", "fusion"):
        raise ValueError(f"mode must be 'mel', 'fdlp', or 'fusion'; got {mode!r}")
    if arch not in ("cnn2d", "bigru"):
        raise ValueError(f"arch must be 'cnn2d' or 'bigru'; got {arch!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for RAVDESS training sweep.")

    seed_everything(seed)
    device = torch.device("cuda")
    if condition == "clean" and (noise_type is not None or snr_db is not None):
        condition = "clean_train_noisy_test" if test_cache_dir is not None else "noisy_train_test"
    is_noisy = (condition != "clean") or (test_cache_dir is not None) or (noise_type is not None) or (snr_db is not None)

    target_csv = log_csv or (LOG_NOISY_CSV if is_noisy else LOG_CSV)
    target_json = log_json or (LOG_NOISY_JSON if is_noisy else LOG_JSON)
    result_dir = os.path.dirname(os.path.abspath(target_csv))
    os.makedirs(result_dir, exist_ok=True)

    eval_cache_dir = test_cache_dir if test_cache_dir is not None else cache_dir
    valid_idx, y_sub, folds_sub, num_classes = load_dataset_meta(cache_dir)
    unique_folds = np.sort(np.unique(folds_sub))

    needed = {"mel", "fdlp"} if mode == "fusion" else {mode}
    train_src = {m: np.load(os.path.join(cache_dir, f"X_{m}.npy"), mmap_mode="r") for m in needed}
    eval_src = (
        {m: np.load(os.path.join(eval_cache_dir, f"X_{m}.npy"), mmap_mode="r") for m in needed}
        if eval_cache_dir != cache_dir
        else train_src
    )
    nbands = int(next(iter(train_src.values())).shape[-2])

    t0 = time.time()
    fold_accs, fold_f1s, fold_train_accs = [], [], []
    oof_true, oof_pred = [], []

    run_ckpt_dir = os.path.join(result_dir, "checkpoints", exp_name)
    if save_checkpoints:
        os.makedirs(run_ckpt_dir, exist_ok=True)

    for fold in unique_folds:
        tr_mask = folds_sub != fold
        te_mask = folds_sub == fold
        tr_i, te_i = valid_idx[tr_mask], valid_idx[te_mask]

        if mode == "fusion":
            mel_tr, mel_te = standardize_fold_pair(_to_nchw(train_src["mel"][tr_i]), _to_nchw(eval_src["mel"][te_i]), mode=norm)
            fdlp_tr, fdlp_te = standardize_fold_pair(_to_nchw(train_src["fdlp"][tr_i]), _to_nchw(eval_src["fdlp"][te_i]), mode=norm)
            x_tr = np.concatenate([mel_tr, fdlp_tr], axis=1)
            x_te = np.concatenate([mel_te, fdlp_te], axis=1)
            del mel_tr, mel_te, fdlp_tr, fdlp_te
        else:
            x_tr, x_te = standardize_fold_pair(_to_nchw(train_src[mode][tr_i]), _to_nchw(eval_src[mode][te_i]), mode=norm)

        if arch == "bigru":
            model = TunableBiGRU(
                input_dim=x_tr.shape[1] * x_tr.shape[2],
                num_classes=num_classes,
                gru_hidden=gru_hidden,
                gru_layers=gru_layers,
                dropout=dropout,
            ).to(device)
        elif mode == "fusion":
            model = FusionCNN2D(
                num_classes=num_classes,
                fusion_type=fusion_type,
                channels=channels,
                dropout=dropout,
                pooling=pooling,
            ).to(device)
        else:
            model = TunableCNN2D(
                in_channels=x_tr.shape[1],
                num_classes=num_classes,
                channels=channels,
                dropout=dropout,
                pooling=pooling,
            ).to(device)

        X_tr_g = torch.from_numpy(np.ascontiguousarray(x_tr)).to(device)
        X_te_g = torch.from_numpy(np.ascontiguousarray(x_te)).to(device)
        y_tr_g = torch.from_numpy(y_sub[tr_mask]).long().to(device)
        y_te_g = torch.from_numpy(y_sub[te_mask]).long().to(device)
        del x_tr, x_te

        best_acc, best_f1, best_tr_acc, best_preds, best_state = run_one_fold(
            model=model,
            X_tr=X_tr_g,
            y_tr=y_tr_g,
            X_te=X_te_g,
            y_te=y_te_g,
            desc=f"{exp_name} | {mode}/{arch} | F{fold}",
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            use_specaug=specaug,
            freq_mask_max=freq_mask_max,
            time_mask_max=time_mask_max,
            label_smoothing=label_smoothing,
            device=device,
            patience=patience,
            min_delta=min_delta,
        )

        fold_accs.append(round(best_acc, 4))
        fold_f1s.append(round(best_f1, 4))
        fold_train_accs.append(round(best_tr_acc, 4))
        oof_true.append(y_sub[te_mask])
        oof_pred.append(best_preds)
        if save_checkpoints and best_state is not None:
            torch.save(best_state, os.path.join(run_ckpt_dir, f"fold{fold}_best.pt"))

        del model, X_tr_g, X_te_g, y_tr_g, y_te_g
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    elapsed = round(time.time() - t0, 2)
    oof_y_true = np.concatenate(oof_true)
    oof_y_pred = np.concatenate(oof_pred)
    oof_acc = round(100.0 * float(np.mean(oof_y_true == oof_y_pred)), 4)
    oof_f1 = round(100.0 * float(f1_score(oof_y_true, oof_y_pred, average="macro", zero_division=0)), 4)
    np.save(os.path.join(result_dir, f"{exp_name}_cm.npy"), confusion_matrix(oof_y_true, oof_y_pred))

    mean_acc = round(float(np.mean(fold_accs)), 4)
    std_acc = round(float(np.std(fold_accs)), 4)
    mean_f1 = round(float(np.mean(fold_f1s)), 4)
    mean_tr = round(float(np.mean(fold_train_accs)), 4)

    clean_acc = lookup_clean_baseline_acc(clean_baseline_exp, mode, clean_csv=LOG_CSV) if is_noisy else None
    acc_delta = round(mean_acc - clean_acc, 4) if clean_acc is not None else None

    print(
        f"\n[{exp_name}] {REP_LABELS[(mode, arch)]} | Condition: {condition} | "
        f"Mean Acc: {mean_acc:.2f}% +/- {std_acc:.2f}% | Mean Macro F1: {mean_f1:.2f}% | "
        f"OOF Acc: {oof_acc:.2f}% | Train Acc: {mean_tr:.2f}%"
        + (f" | Delta vs Clean: {acc_delta:+.2f} pp" if acc_delta is not None else "")
        + f" ({elapsed}s)"
    )

    rec = {
        "dataset": "ravdess",
        "condition": condition,
        "noise_type": noise_type,
        "snr_db": snr_db,
        "exp_name": exp_name,
        "representation": REP_LABELS[(mode, arch)],
        "arch": arch,
        "mode": mode,
        "fusion_type": fusion_type if (mode == "fusion" and arch == "cnn2d") else None,
        "nbands": nbands,
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "acc_delta_vs_clean": acc_delta,
        "mean_f1": mean_f1,
        "oof_acc": oof_acc,
        "oof_f1": oof_f1,
        "mean_train_acc": mean_tr,
        "elapsed_sec": elapsed,
        "fold_accs": fold_accs,
        "fold_f1s": fold_f1s,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "channels": str(channels) if arch == "cnn2d" else None,
        "gru_hidden": gru_hidden if arch == "bigru" else None,
        "dropout": dropout,
        "pooling": pooling if arch == "cnn2d" else "attn",
        "label_smoothing": label_smoothing,
        "norm": norm,
        "specaug": specaug,
        "cache_dir": cache_dir,
        "test_cache_dir": test_cache_dir,
        "clean_baseline_exp": clean_baseline_exp,
    }
    append_records([rec], log_csv=target_csv, log_json=target_json)
    return rec


def _completed_runs(csv_path: str) -> set[str]:
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return set()
    df = pd.read_csv(csv_path)
    return set(df["exp_name"].dropna().astype(str)) if "exp_name" in df.columns else set()


def main():
    global RESULTS_DIR, LOG_CSV, LOG_JSON, LOG_NOISY_CSV, LOG_NOISY_JSON
    parser = argparse.ArgumentParser(description="Run 5-fold RAVDESS benchmark sweep.")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE)
    parser.add_argument("--test-cache-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument(
        "--condition",
        type=str,
        default="clean",
        choices=["clean", "clean_train_noisy_test", "noisy_train_test"],
    )
    parser.add_argument("--noise-type", type=str, default=None)
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["mel", "fdlp", "fusion"],
        default=["mel", "fdlp", "fusion"],
    )
    parser.add_argument("--fusion-type", type=str, default="gated", choices=["gated", "concat"])
    parser.add_argument("--include-bigru", action="store_true")
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--no-checkpoints", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech.csv")
    LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech.json")
    LOG_NOISY_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.csv")
    LOG_NOISY_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.json")

    probe_name = "X_fdlp.npy" if os.path.exists(os.path.join(args.cache_dir, "X_fdlp.npy")) else "X_mel.npy"
    nbands = int(np.load(os.path.join(args.cache_dir, probe_name), mmap_mode="r").shape[-2])

    cond_suffix = ""
    if args.condition != "clean":
        noise_tag = f"_{args.noise_type}" if args.noise_type else ""
        snr_tag = f"_{int(args.snr_db) if args.snr_db is not None and args.snr_db.is_integer() else args.snr_db}dB" if args.snr_db is not None else ""
        cond_suffix = f"_{args.condition}{noise_tag}{snr_tag}"

    target_log = LOG_NOISY_CSV if (args.condition != "clean" or args.test_cache_dir is not None) else LOG_CSV
    done = _completed_runs(target_log) if args.skip_completed else set()

    suite = []
    if "mel" in args.modes:
        clean_name = f"ravdess_b{nbands}_mel_cnn2d_e{args.epochs}_do42_avgmax_ls005_norm1"
        suite.append(dict(
            exp_name=f"{clean_name}{cond_suffix}",
            clean_baseline_exp=clean_name if args.condition != "clean" else None,
            mode="mel", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.42, norm=True,
        ))
        if args.include_bigru:
            clean_gru = f"ravdess_b{nbands}_mel_bigru_e{args.epochs}_do35_ls005_perband"
            suite.append(dict(
                exp_name=f"{clean_gru}{cond_suffix}",
                clean_baseline_exp=clean_gru if args.condition != "clean" else None,
                mode="mel", arch="bigru", epochs=args.epochs, batch_size=args.batch_size,
                lr=1e-3, weight_decay=5e-4, dropout=0.35, norm="per_band",
            ))

    if "fdlp" in args.modes:
        clean_name = f"ravdess_b{nbands}_fdlp_cnn2d_e{args.epochs}_do35_avgmax_ls005_norm1"
        suite.append(dict(
            exp_name=f"{clean_name}{cond_suffix}",
            clean_baseline_exp=clean_name if args.condition != "clean" else None,
            mode="fdlp", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=1e-4, dropout=0.35, norm=True,
        ))
        if args.include_bigru:
            clean_gru = f"ravdess_b{nbands}_fdlp_bigru_e{args.epochs}_do35_ls005_perband"
            suite.append(dict(
                exp_name=f"{clean_gru}{cond_suffix}",
                clean_baseline_exp=clean_gru if args.condition != "clean" else None,
                mode="fdlp", arch="bigru", epochs=args.epochs, batch_size=args.batch_size,
                lr=1e-3, weight_decay=5e-4, dropout=0.35, norm="per_band",
            ))

    if "fusion" in args.modes:
        clean_name = f"ravdess_b{nbands}_fusion_{args.fusion_type}_cnn2d_e{args.epochs}_do40_avgmax_ls005_norm1"
        suite.append(dict(
            exp_name=f"{clean_name}{cond_suffix}",
            clean_baseline_exp=clean_name if args.condition != "clean" else None,
            mode="fusion", arch="cnn2d", fusion_type=args.fusion_type,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
        ))

    for cfg in suite:
        if cfg["exp_name"] in done:
            print(f"[SKIP] Already completed: {cfg['exp_name']}", flush=True)
            continue
        run_experiment(
            cache_dir=args.cache_dir,
            test_cache_dir=args.test_cache_dir,
            condition=args.condition,
            noise_type=args.noise_type,
            snr_db=args.snr_db,
            patience=args.patience,
            save_checkpoints=not args.no_checkpoints,
            **cfg,
        )


if __name__ == "__main__":
    main()