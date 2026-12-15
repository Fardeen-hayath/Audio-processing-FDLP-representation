"""10-fold official cross-validation benchmark for UrbanSound8K (Log-Mel vs. FDLP)."""

import argparse
import gc
import json
import os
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
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log_us8k.csv")
LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log_us8k.json")

REP_LABELS = {
    ("mel", "cnn2d"): "Log-Mel (2D CNN)",
    ("fdlp", "cnn2d"): "FDLP Gain-Norm (2D CNN)",
    ("fdlp_nonorm", "cnn2d"): "FDLP No-Gain-Norm (2D CNN)",
    ("mel", "bigru"): "Log-Mel (BiGRU+Attn)",
    ("fdlp", "bigru"): "FDLP Gain-Norm (BiGRU+Attn)",
    ("fdlp_nonorm", "bigru"): "FDLP No-Gain-Norm (BiGRU+Attn)",
}


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_nchw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return arr[:, None, :, :] if arr.ndim == 3 else arr


def standardize_fold_pair(x_tr: np.ndarray, x_te: np.ndarray, mode: str | bool = True, clip_val: float = 10.0):
    tr = np.nan_to_num(x_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    te = np.nan_to_num(x_te.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mode is False or mode == "none":
        return tr, te
    if mode == "per_band":
        # Per-sample, per-band z-score across time (axis=3)
        tr_mean = tr.mean(axis=3, keepdims=True)
        tr_std = np.where(tr.std(axis=3, keepdims=True) < 1e-6, 1.0, tr.std(axis=3, keepdims=True))
        te_mean = te.mean(axis=3, keepdims=True)
        te_std = np.where(te.std(axis=3, keepdims=True) < 1e-6, 1.0, te.std(axis=3, keepdims=True))
        return (
            np.clip((tr - tr_mean) / tr_std, -clip_val, clip_val),
            np.clip((te - te_mean) / te_std, -clip_val, clip_val),
        )
    mean = tr.mean(axis=(0, 2, 3), keepdims=True)
    std = tr.std(axis=(0, 2, 3), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        np.clip((tr - mean) / std, -clip_val, clip_val),
        np.clip((te - mean) / std, -clip_val, clip_val),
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
        out_dim = prev_c * 2 if pooling == "avg+max" else prev_c
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        parts = []
        if self.avg_pool is not None:
            parts.append(self.avg_pool(feat).flatten(1))
        if self.max_pool is not None:
            parts.append(self.max_pool(feat).flatten(1))
        pooled = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return self.head(pooled)


class TunableBiGRU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        nbands: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels * nbands,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.reshape(b, c * h, w).transpose(1, 2)
        gru_out, _ = self.gru(seq)
        weights = torch.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(weights * gru_out, dim=1)
        return self.head(context)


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
    label_smoothing: float,
    device: torch.device,
):
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

    n_train = X_tr.shape[0]
    n_test = X_te.shape[0]
    best_acc = 0.0
    best_f1 = 0.0
    best_train_acc = 0.0
    best_preds = None
    best_state = None

    pbar = tqdm(range(epochs), desc=desc, leave=True)
    for _ in pbar:
        model.train()
        perm = torch.randperm(n_train, device=device)
        train_correct = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = X_tr[idx]
            by = y_tr[idx]
            if use_specaug:
                bx = spec_augment_batch(bx, freq_mask_max=freq_mask_max)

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

        if val_acc > best_acc:
            best_acc = val_acc
            best_f1 = val_f1
            best_train_acc = train_acc
            best_preds = y_pred
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        pbar.set_postfix(tr=f"{train_acc:.1f}%", val=f"{val_acc:.1f}%", best=f"{best_acc:.1f}%")

    return best_acc, best_f1, best_train_acc, best_preds, best_state


def append_records(new_recs: list[dict]) -> pd.DataFrame:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    existing = []
    if os.path.exists(LOG_JSON) and os.path.getsize(LOG_JSON) > 0:
        with open(LOG_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing.extend(new_recs)
    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    df = pd.DataFrame(existing)
    df.to_csv(LOG_CSV, index=False)
    return df


def run_experiment(
    exp_name: str,
    mode: str = "fdlp",
    arch: str = "cnn2d",
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    channels=(64, 128, 256, 512),
    gru_hidden: int = 128,
    gru_layers: int = 2,
    dropout: float = 0.40,
    pooling: str = "avg+max",
    label_smoothing: float = 0.05,
    norm: str | bool = True,
    specaug: bool = False,
    freq_mask_max: int = 4,
    cache_dir: str = DEFAULT_CACHE,
    save_checkpoints: bool = True,
    seed: int = 42,
):
    if mode not in ("mel", "fdlp", "fdlp_nonorm"):
        raise ValueError(f"mode must be 'mel', 'fdlp', or 'fdlp_nonorm'; got {mode!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for US8K training sweep.")

    seed_everything(seed)
    device = torch.device("cuda")
    y_all = np.load(os.path.join(cache_dir, "y.npy"))
    folds_all = np.load(os.path.join(cache_dir, "folds.npy"))
    src_arr = np.load(os.path.join(cache_dir, f"X_{mode}.npy"), mmap_mode="r")

    num_classes = int(y_all.max()) + 1
    nbands = int(src_arr.shape[-2])
    unique_folds = np.sort(np.unique(folds_all))

    t0 = time.time()
    fold_accs, fold_f1s, fold_train_accs = [], [], []
    oof_true, oof_pred = [], []

    if save_checkpoints:
        run_ckpt_dir = os.path.join(CKPT_DIR, exp_name)
        os.makedirs(run_ckpt_dir, exist_ok=True)

    for fold in unique_folds:
        tr_mask = folds_all != fold
        te_mask = folds_all == fold

        x_tr, x_te = standardize_fold_pair(
            _to_nchw(src_arr[tr_mask]),
            _to_nchw(src_arr[te_mask]),
            mode=norm,
        )

        if arch == "bigru":
            model = TunableBiGRU(
                in_channels=x_tr.shape[1],
                nbands=nbands,
                num_classes=num_classes,
                hidden_size=gru_hidden,
                num_layers=gru_layers,
                dropout=dropout,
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
        y_tr_g = torch.from_numpy(y_all[tr_mask]).long().to(device)
        y_te_g = torch.from_numpy(y_all[te_mask]).long().to(device)
        del x_tr, x_te

        best_acc, best_f1, best_tr_acc, best_preds, best_state = run_one_fold(
            model=model,
            X_tr=X_tr_g,
            y_tr=y_tr_g,
            X_te=X_te_g,
            y_te=y_te_g,
            desc=f"{exp_name} | {mode}/{arch} | F{fold}/10",
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            use_specaug=specaug,
            freq_mask_max=freq_mask_max,
            label_smoothing=label_smoothing,
            device=device,
        )

        fold_accs.append(round(best_acc, 4))
        fold_f1s.append(round(best_f1, 4))
        fold_train_accs.append(round(best_tr_acc, 4))
        oof_true.append(y_all[te_mask])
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

    cm = confusion_matrix(oof_y_true, oof_y_pred)
    np.save(os.path.join(RESULTS_DIR, f"{exp_name}_cm.npy"), cm)

    mean_acc = round(float(np.mean(fold_accs)), 4)
    std_acc = round(float(np.std(fold_accs)), 4)
    mean_f1 = round(float(np.mean(fold_f1s)), 4)
    mean_tr = round(float(np.mean(fold_train_accs)), 4)
    rep_label = REP_LABELS.get((mode, arch), f"{mode} ({arch})")

    print(
        f"\n[{exp_name}] {rep_label} | "
        f"10-Fold Mean Acc: {mean_acc:.2f}% +/- {std_acc:.2f}% | "
        f"Mean Macro F1: {mean_f1:.2f}% | OOF Acc: {oof_acc:.2f}% | "
        f"Train Acc: {mean_tr:.2f}% ({elapsed}s)"
    )

    rec = {
        "exp_name": exp_name,
        "representation": rep_label,
        "mode": mode,
        "arch": arch,
        "nbands": nbands,
        "mean_acc": mean_acc,
        "std_acc": std_acc,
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
        "pooling": pooling if arch == "cnn2d" else "attention",
        "label_smoothing": label_smoothing,
        "norm": norm,
        "specaug": specaug,
    }
    append_records([rec])
    return rec

def main():
    parser = argparse.ArgumentParser(description="Run 10-fold UrbanSound8K benchmark sweep (Mel vs. FDLP).")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["mel", "fdlp", "fdlp_nonorm"],
        default=["mel", "fdlp", "fdlp_nonorm"],
    )
    args = parser.parse_args()

    nbands = int(np.load(os.path.join(args.cache_dir, "X_fdlp.npy"), mmap_mode="r").shape[-2])
    suite = []

    if "mel" in args.modes:
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_mel_cnn2d_e{args.epochs}_avgmax_ls005_norm1",
            mode="mel", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
        ))
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_mel_bigru_e{args.epochs}_ls005_perband",
            mode="mel", arch="bigru", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.35, norm="per_band",
        ))

    if "fdlp" in args.modes:
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm1_cnn2d_e{args.epochs}_avgmax_ls005_norm1",
            mode="fdlp", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
        ))
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm1_cnn2d_e{args.epochs}_avgmax_ls005_norm0",
            mode="fdlp", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=False,
        ))
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm1_bigru_e{args.epochs}_ls005_perband",
            mode="fdlp", arch="bigru", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.35, norm="per_band",
        ))

    if "fdlp_nonorm" in args.modes:
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm0_cnn2d_e{args.epochs}_avgmax_ls005_norm1",
            mode="fdlp_nonorm", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=True,
        ))
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm0_cnn2d_e{args.epochs}_avgmax_ls005_norm0",
            mode="fdlp_nonorm", arch="cnn2d", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.40, norm=False,
        ))
        suite.append(dict(
            exp_name=f"us8k_b{nbands}_fdlp_gainnorm0_bigru_e{args.epochs}_ls005_perband",
            mode="fdlp_nonorm", arch="bigru", epochs=args.epochs, batch_size=args.batch_size,
            lr=1e-3, weight_decay=5e-4, dropout=0.35, norm="per_band",
        ))

    for cfg in suite:
        run_experiment(cache_dir=args.cache_dir, **cfg)
        
if __name__ == "__main__":
    main()