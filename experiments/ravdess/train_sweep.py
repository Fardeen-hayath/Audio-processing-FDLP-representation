"""Train the existing RAVDESS Log-Mel/FDLP 2D-CNN parameter sweeps."""

import gc
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

# ==============================================================================
# 1. SWEEP SETTINGS (Anchored to script directory; per-config tunables)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
USE_ESC10_ONLY = False
BATCH_SIZE = 64
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech.csv")
LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech.json")

REP_LABELS = {
    "mel": "Log-Mel (2D CNN)",
    "fdlp": "FDLP (2D CNN)",
}

# Tuple format:
# (sweep_tag, modes, epochs, lr, weight_decay, channels, dropout, pooling, label_smoothing, use_norm, use_specaug, freq_mask_max)
# Tuple format:
# (sweep_tag, modes, epochs, lr, weight_decay, channels, dropout, pooling, label_smoothing, use_norm, use_specaug, freq_mask_max)
CONFIGS = [
    # --- RAVDESS: Log-Mel (baseline -> avg+max without LS -> avg+max with LS at do=0.45 & 0.42) ---
    ("ravdess_mel_e80_do45_avg_ls0",      ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg",     0.0,  True, False, 4),
    ("ravdess_mel_e80_do45_avgmax_ls0",   ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.0,  True, False, 4),
    ("ravdess_mel_e80_do45_avgmax_ls005", ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.05, True, False, 4),
    ("ravdess_mel_e80_do42_avgmax_ls005", ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.42, "avg+max", 0.05, True, False, 4),

    # --- RAVDESS: FDLP (80-ep avg baseline -> avg+max without LS -> avg+max with LS) ---
    ("ravdess_fdlp_e80_do35_avg_ls0",     ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg",     0.0,  True, False, 4),
    ("ravdess_fdlp_e80_do35_avgmax_ls0",  ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.0,  True, False, 4),
    ("ravdess_fdlp_e80_do35_avgmax_ls005",("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, True, False, 4),
]


# --- ESC-50 EQUIVALENT BLOCK (Swap in when running inside env_esc50) ---
# CONFIGS = [
#     ("esc50_fdlp_e80_do40_avgmax_ls005",  ("fdlp",), 80, 1e-3, 5e-4, (64, 128, 256, 512), 0.40, "avg+max", 0.05, False, False, 4),
#     ("esc50_fdlp_e80_do35_avgmax_ls005",  ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, False, False, 4),
#     ("esc50_mel_e60_do35_avgmax_ls005",   ("mel",),  60, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, True,  False, 4),
#     ("esc50_mel_e80_do45_avgmax_ls005",   ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.05, True,  False, 4),
# ]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. DATA, NORMALIZATION, AUGMENTATION & TUNABLE MODEL
# ==============================================================================
def load_dataset_meta():
    y_path = os.path.join(CACHE_DIR, "y.npy")
    folds_path = os.path.join(CACHE_DIR, "folds.npy")
    if os.path.exists(y_path) and os.path.exists(folds_path):
        y_arr = np.load(y_path, mmap_mode="r")
        folds_arr = np.load(folds_path, mmap_mode="r")
    else:
        raise FileNotFoundError(
            f"RAVDESS label/fold cache missing under {CACHE_DIR}. Run "
            "`python experiments/ravdess/prepare_features.py --audio-dir "
            "experiments/ravdess/data/raw_wavs` first."
        )

    if USE_ESC10_ONLY:
        esc10_classes = {0, 1, 7, 10, 11, 20, 38, 40, 41, 47}
        mask = np.array([int(c) in esc10_classes for c in y_arr], dtype=bool)
        valid_idx = np.where(mask)[0]
        uniq = np.sort(np.unique(y_arr[valid_idx]))
        cmap = {int(c): i for i, c in enumerate(uniq)}
        y_sub = np.array([cmap[int(c)] for c in y_arr[valid_idx]], dtype=np.int64)
        folds_sub = np.asarray(folds_arr[valid_idx], dtype=np.int64)
    else:
        valid_idx = np.arange(len(y_arr))
        y_sub = np.asarray(y_arr, dtype=np.int64)
        folds_sub = np.asarray(folds_arr, dtype=np.int64)

    return valid_idx, y_sub, folds_sub, int(np.max(y_sub)) + 1


def _to_nchw(arr):
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        return a[:, np.newaxis, :, :]
    if a.ndim == 4:
        return a
    raise ValueError(f"Expected 3D or 4D array, got {a.shape}")


def standardize_fold_pair(x_tr, x_te, use_norm=True, clip_val=10.0, out_dtype=np.float16):
    tr = np.nan_to_num(x_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    te = np.nan_to_num(x_te.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if not use_norm:
        return (
            np.clip(tr, -65000.0, 65000.0).astype(out_dtype),
            np.clip(te, -65000.0, 65000.0).astype(out_dtype),
        )
    mean = tr.mean(axis=(0, 2, 3), keepdims=True)
    std = tr.std(axis=(0, 2, 3), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        np.clip((tr - mean) / std, -clip_val, clip_val).astype(out_dtype),
        np.clip((te - mean) / std, -clip_val, clip_val).astype(out_dtype),
    )


def spec_augment_batch(bx, enabled=True, freq_mask_max=4, time_mask_max=20):
    if not enabled or bx.ndim != 4:
        return bx
    out = bx.clone()
    _, _, h, w = out.shape
    fill_val = float(out.mean().item())

    if h > 4 and freq_mask_max > 0:
        f_len = int(torch.randint(1, min(freq_mask_max, max(2, h // 4)) + 1, (1,)).item())
        f0 = int(torch.randint(0, max(1, h - f_len + 1), (1,)).item())
        out[:, :, f0 : f0 + f_len, :] = fill_val

    if w > 8 and time_mask_max > 0:
        t_len = int(torch.randint(1, min(time_mask_max, max(2, w // 4)) + 1, (1,)).item())
        t0 = int(torch.randint(0, max(1, w - t_len + 1), (1,)).item())
        out[:, :, :, t0 : t0 + t_len] = fill_val

    return out


class TunableCNN2D(nn.Module):
    def __init__(self, in_channels, num_classes, channels=(32, 64, 128, 256), dropout=0.3, pooling="avg+max"):
        super().__init__()
        if pooling not in {"avg", "max", "avg+max"}:
            raise ValueError(f"Unsupported pooling mode: {pooling!r}")
        self.pooling = pooling

        layers = []
        prev_c = in_channels
        for idx, c in enumerate(channels):
            layers.extend([
                nn.Conv2d(prev_c, c, kernel_size=3, padding=1),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            ])
            if idx < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            prev_c = c

        self.features = nn.Sequential(*layers)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1)) if "avg" in pooling else None
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1)) if "max" in pooling else None
        head_in = prev_c * 2 if pooling == "avg+max" else prev_c

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x):
        feat = self.features(x)
        parts = []
        if self.avg_pool is not None:
            parts.append(self.avg_pool(feat).flatten(1))
        if self.max_pool is not None:
            parts.append(self.max_pool(feat).flatten(1))
        pooled = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return self.head(pooled)


# ==============================================================================
# 3. FOLD LOOP & LOGGING
# ==============================================================================
def run_one_fold(
    model,
    X_tr_gpu,
    y_tr_gpu,
    X_te_gpu,
    y_te_gpu,
    desc,
    epochs,
    lr,
    weight_decay,
    use_specaug,
    freq_mask_max,
    label_smoothing=0.05,
):
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_train = X_tr_gpu.shape[0]
    n_test = X_te_gpu.shape[0]
    best_acc = 0.0
    pbar = tqdm(range(epochs), desc=desc, leave=True)

    for _ in pbar:
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            bx = X_tr_gpu[idx].float()
            by = y_tr_gpu[idx]
            if use_specaug:
                bx = spec_augment_batch(bx, enabled=True, freq_mask_max=freq_mask_max)

            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, n_test, BATCH_SIZE):
                bx_te = X_te_gpu[start : start + BATCH_SIZE].float()
                by_te = y_te_gpu[start : start + BATCH_SIZE]
                correct += (model(bx_te).argmax(dim=1) == by_te).sum().item()
        val_acc = 100.0 * correct / max(n_test, 1)
        if val_acc > best_acc:
            best_acc = val_acc
        pbar.set_postfix(val=f"{val_acc:.1f}%", best=f"{best_acc:.1f}%")

    del optimizer, scheduler
    return best_acc


def append_records(new_recs):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    existing = []
    if os.path.exists(LOG_JSON):
        with open(LOG_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing.extend(new_recs)
    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    df = pd.DataFrame(existing)
    df.to_csv(LOG_CSV, index=False)
    return df


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The RAVDESS sweep requires a CUDA-enabled PyTorch install and GPU. "
            "Feature preparation and the FDLP smoke test can run on CPU."
        )
    global DEVICE
    DEVICE = torch.device("cuda")

    valid_idx, y_sub, folds_sub, num_classes = load_dataset_meta()
    src_map = {
        "mel": np.load(os.path.join(CACHE_DIR, "X_mel.npy"), mmap_mode="r"),
        "fdlp": np.load(os.path.join(CACHE_DIR, "X_fdlp.npy"), mmap_mode="r"),
    }
    unique_folds = np.sort(np.unique(folds_sub))

    for (
        sweep_tag,
        modes,
        epochs,
        lr,
        wd,
        channels,
        dropout,
        pooling,
        label_smoothing,
        use_norm,
        use_specaug,
        f_mask,
    ) in CONFIGS:
        exp_name = (
            f"{sweep_tag}_ch{'-'.join(map(str, channels))}_do{dropout}"
            f"_pool-{pooling}_ls{label_smoothing}_norm{int(use_norm)}"
        )
        batch_recs = []

        for mode in modes:
            rep_label = REP_LABELS[mode]
            t0 = time.time()
            fold_accs = []
            for fold in unique_folds:
                tr_mask = folds_sub != fold
                te_mask = folds_sub == fold
                tr_i, te_i = valid_idx[tr_mask], valid_idx[te_mask]

                x_tr, x_te = standardize_fold_pair(
                    _to_nchw(src_map[mode][tr_i]),
                    _to_nchw(src_map[mode][te_i]),
                    use_norm=use_norm,
                )
                model = TunableCNN2D(
                    in_channels=x_tr.shape[1],
                    num_classes=num_classes,
                    channels=channels,
                    dropout=dropout,
                    pooling=pooling,
                ).to(DEVICE)

                X_tr_g = torch.from_numpy(np.ascontiguousarray(x_tr)).to(DEVICE)
                X_te_g = torch.from_numpy(np.ascontiguousarray(x_te)).to(DEVICE)
                y_tr_g = torch.from_numpy(y_sub[tr_mask]).long().to(DEVICE)
                y_te_g = torch.from_numpy(y_sub[te_mask]).long().to(DEVICE)
                del x_tr, x_te

                best_acc = run_one_fold(
                    model,
                    X_tr_g,
                    y_tr_g,
                    X_te_g,
                    y_te_g,
                    f"{exp_name} | {mode} | F{fold}",
                    epochs=epochs,
                    lr=lr,
                    weight_decay=wd,
                    use_specaug=use_specaug,
                    freq_mask_max=f_mask,
                    label_smoothing=label_smoothing,
                )
                fold_accs.append(round(best_acc, 4))

                del model, X_tr_g, X_te_g, y_tr_g, y_te_g
                gc.collect()
                torch.cuda.empty_cache()

            torch.cuda.synchronize()
            elapsed = round(time.time() - t0, 2)
            mean_acc = round(float(np.mean(fold_accs)), 4)
            std_acc = round(float(np.std(fold_accs)), 4)
            print(f"[{exp_name}] {rep_label}: {mean_acc:.2f}% +/- {std_acc:.2f}% ({elapsed}s)")

            batch_recs.append({
                "exp_name": exp_name,
                "representation": rep_label,
                "mode": mode,
                "mean_acc": mean_acc,
                "std_acc": std_acc,
                "elapsed_sec": elapsed,
                "fold_accs": fold_accs,
                "epochs": epochs,
                "batch_size": BATCH_SIZE,
                "lr": lr,
                "weight_decay": wd,
                "channels": str(channels),
                "dropout": dropout,
                "pooling": pooling,
                "label_smoothing": label_smoothing,
                "norm": use_norm,
                "specaug": use_specaug,
                "freq_mask_max": f_mask,
                "esc10_only": USE_ESC10_ONLY,
            })

        df_all = append_records(batch_recs)
        print(f"Saved {len(batch_recs)} runs -> {LOG_CSV} (total rows: {len(df_all)})\n")


if __name__ == "__main__":
    main()