"""Train the existing ESC-50 Log-Mel/FDLP 2D-CNN parameter sweeps."""

import gc
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# ==============================================================================
# 1. SWEEP SETTINGS (Anchored to script directory; per-config tunables)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
USE_ESC10_ONLY = False
BATCH_SIZE = 64
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log.csv")
LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log.json")
DATASET_DIR = os.path.join(SCRIPT_DIR, "data", "ESC-50-master")

REP_LABELS = {
    "mel": "Log-Mel (2D CNN)",
    "fdlp": "FDLP (2D CNN)",
    "fusion": "Log-Mel + FDLP Fusion (2D CNN)",
}

# Tuple format for each entry in CONFIGS (12 elements):
#   (sweep_tag, modes, epochs, lr, weight_decay, channels, dropout,
#    pooling, label_smoothing, use_norm, use_specaug, freq_mask_max)
#
# What each field in the tuple does:
#   1. sweep_tag (str): Base prefix used to build the experiment name in logs.
#   2. modes (tuple[str, ...]): Feature representations to train/evaluate in this
#        config (e.g., ("fdlp",), ("mel",), or both).
#   3. epochs (int): Number of training epochs per cross-validation fold.
#   4. lr (float): Initial learning rate for AdamW (decayed via CosineAnnealingLR).
#   5. weight_decay (float): L2 weight decay regularization strength in AdamW.
#   6. channels (tuple[int, ...]): Output channel widths for each 2D conv stage in
#        TunableCNN2D (e.g., (64, 128, 256, 512)).
#   7. dropout (float): Dropout probability applied before the final linear layer.
#   8. pooling (str): Global spatial pooling mode after conv layers ("avg",
#        "max", or "avg+max" concatenation).
#   9. label_smoothing (float): Label smoothing factor passed to CrossEntropyLoss
#        (0.0 disables smoothing).
#  10. use_norm (bool): Whether to per-fold standardize features to zero mean and
#        unit variance (clipped to [-10, 10]) before training/eval.
#  11. use_specaug (bool): Whether to apply SpecAugment frequency and time
#        masking on training batches.
#  12. freq_mask_max (int): Maximum number of frequency bins masked per batch
#        when use_specaug is True.
#
# Note: Band count (nbands) is set when generating feature caches via
# prepare_features.py --nbands <N> (and passed as nbands / cache_dir when
# calling run_experiment(...) from run_overnight_all.py), rather than stored
# inside legacy 12-element CONFIGS tuples.
CONFIGS = [
    ("esc50_fdlp_e80_do40_avgmax_ls005",  ("fdlp",), 80, 1e-3, 5e-4, (64, 128, 256, 512), 0.40, "avg+max", 0.05, False, False, 4),
    ("esc50_fdlp_e80_do35_avgmax_ls005",  ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, False, False, 4),
    ("esc50_mel_e60_do35_avgmax_ls005",   ("mel",),  60, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, True,  False, 4),
    ("esc50_mel_e80_do45_avgmax_ls005",   ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.05, True,  False, 4),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. DATA, NORMALIZATION, AUGMENTATION & TUNABLE MODEL
# ==============================================================================
def load_dataset_meta(cache_dir=CACHE_DIR):
    y_path = os.path.join(cache_dir, "y.npy")
    folds_path = os.path.join(cache_dir, "folds.npy")
    if os.path.exists(y_path) and os.path.exists(folds_path):
        y_arr = np.load(y_path, mmap_mode="r")
        folds_arr = np.load(folds_path, mmap_mode="r")
    else:
        meta_df = pd.read_csv(os.path.join(DATASET_DIR, "meta", "esc50.csv"))
        y_arr = meta_df["target"].to_numpy(dtype=np.int64)
        folds_arr = meta_df["fold"].to_numpy(dtype=np.int64)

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


class FusionCNN2D(nn.Module):
    def __init__(
        self,
        num_classes,
        fusion_type="gated",
        channels=(64, 128, 256, 512),
        dropout=0.40,
        pooling="avg+max",
    ):
        super().__init__()
        if fusion_type not in {"gated", "concat"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")
        self.fusion_type = fusion_type
        self.mel_branch = TunableCNN2D(1, num_classes, channels=channels, dropout=dropout, pooling=pooling)
        self.fdlp_branch = TunableCNN2D(1, num_classes, channels=channels, dropout=dropout, pooling=pooling)

        feat_dim = self.mel_branch.head[2].in_features
        if fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.Sigmoid(),
            )
            fused_dim = feat_dim
        else:
            fused_dim = feat_dim * 2

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def _pool_features(self, branch, x):
        feat = branch.features(x)
        parts = []
        if branch.avg_pool is not None:
            parts.append(branch.avg_pool(feat).flatten(1))
        if branch.max_pool is not None:
            parts.append(branch.max_pool(feat).flatten(1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def forward(self, x):
        if isinstance(x, (tuple, list)):
            x_mel, x_fdlp = x
        else:
            x_mel, x_fdlp = x[:, 0:1], x[:, 1:2]

        f_mel = self._pool_features(self.mel_branch, x_mel)
        f_fdlp = self._pool_features(self.fdlp_branch, x_fdlp)
        if f_mel.shape[-1] != f_fdlp.shape[-1]:
            f_fdlp = F.interpolate(f_fdlp.unsqueeze(1), size=f_mel.shape[-1], mode="linear", align_corners=False).squeeze(1)

        if self.fusion_type == "gated":
            gate_w = self.gate(torch.cat([f_mel, f_fdlp], dim=1))
            fused = gate_w * f_mel + (1.0 - gate_w) * f_fdlp
        else:
            fused = torch.cat([f_mel, f_fdlp], dim=1)

        return self.classifier(fused)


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


def run_experiment(
    exp_name=None,
    sweep_tag="esc50_sweep",
    modes=("fdlp",),
    mode=None,
    fusion_type="gated",
    epochs=80,
    lr=1e-3,
    weight_decay=1e-4,
    channels=(64, 128, 256, 512),
    dropout=0.35,
    pooling="avg+max",
    label_smoothing=0.05,
    norm=True,
    specaug=False,
    freq_mask_max=4,
    cache_dir=None,
    nbands=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The ESC-50 sweep requires a CUDA-enabled PyTorch install and GPU. "
            "Feature preparation and the FDLP smoke test can run on CPU."
        )
    global DEVICE
    DEVICE = torch.device("cuda")

    resolved_cache = os.fspath(cache_dir) if cache_dir is not None else CACHE_DIR
    target_modes = (mode,) if mode is not None else tuple(modes)
    channels = tuple(channels)

    valid_idx, y_sub, folds_sub, num_classes = load_dataset_meta(resolved_cache)
    needed_arrays = {"mel", "fdlp"} if "fusion" in target_modes else set(target_modes)
    src_map = {}
    for m in needed_arrays:
        arr_path = os.path.join(resolved_cache, f"X_{m}.npy")
        if not os.path.exists(arr_path):
            raise FileNotFoundError(f"Missing feature array: {arr_path}")
        src_map[m] = np.load(arr_path, mmap_mode="r")

    inferred_nbands = nbands
    if inferred_nbands is None and src_map:
        first_arr = next(iter(src_map.values()))
        if first_arr.ndim >= 3:
            inferred_nbands = int(first_arr.shape[-2])

    base_name = exp_name or (
        f"{sweep_tag}_ch{'-'.join(map(str, channels))}_do{dropout}"
        f"_pool-{pooling}_ls{label_smoothing}_norm{int(norm)}"
    )
    unique_folds = np.sort(np.unique(folds_sub))
    batch_recs = []

    for m in target_modes:
        if m not in REP_LABELS:
            raise ValueError(f"Unsupported ESC-50 mode: {m!r}")
        rep_label = REP_LABELS[m]
        run_name = base_name if len(target_modes) == 1 else f"{base_name}_{m}"
        t0 = time.time()
        fold_accs = []

        for fold in unique_folds:
            tr_mask = folds_sub != fold
            te_mask = folds_sub == fold
            tr_i, te_i = valid_idx[tr_mask], valid_idx[te_mask]

            if m == "fusion":
                mel_tr, mel_te = standardize_fold_pair(
                    _to_nchw(src_map["mel"][tr_i]),
                    _to_nchw(src_map["mel"][te_i]),
                    use_norm=norm,
                )
                fdlp_tr, fdlp_te = standardize_fold_pair(
                    _to_nchw(src_map["fdlp"][tr_i]),
                    _to_nchw(src_map["fdlp"][te_i]),
                    use_norm=norm,
                )
                x_tr = np.concatenate([mel_tr, fdlp_tr], axis=1)
                x_te = np.concatenate([mel_te, fdlp_te], axis=1)
                del mel_tr, mel_te, fdlp_tr, fdlp_te
                model = FusionCNN2D(
                    num_classes=num_classes,
                    fusion_type=fusion_type,
                    channels=channels,
                    dropout=dropout,
                    pooling=pooling,
                ).to(DEVICE)
            else:
                x_tr, x_te = standardize_fold_pair(
                    _to_nchw(src_map[m][tr_i]),
                    _to_nchw(src_map[m][te_i]),
                    use_norm=norm,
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
                f"{run_name} | {m} | F{fold}",
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay,
                use_specaug=specaug,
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
        print(f"[{run_name}] {rep_label}: {mean_acc:.2f}% +/- {std_acc:.2f}% ({elapsed}s)")

        batch_recs.append({
            "exp_name": run_name,
            "representation": rep_label,
            "mode": m,
            "fusion_type": fusion_type if m == "fusion" else None,
            "nbands": inferred_nbands,
            "cache_dir": resolved_cache,
            "mean_acc": mean_acc,
            "std_acc": std_acc,
            "elapsed_sec": elapsed,
            "fold_accs": fold_accs,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "lr": lr,
            "weight_decay": wd if (wd := weight_decay) is not None else 1e-4,
            "channels": str(channels),
            "dropout": dropout,
            "pooling": pooling,
            "label_smoothing": label_smoothing,
            "norm": norm,
            "specaug": specaug,
            "freq_mask_max": f_mask,
            "esc10_only": USE_ESC10_ONLY,
        })

    df_all = append_records(batch_recs)
    print(f"Saved {len(batch_recs)} runs -> {LOG_CSV} (total rows: {len(df_all)})\n")
    return batch_recs


def main():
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
        run_experiment(
            sweep_tag=sweep_tag,
            modes=modes,
            epochs=epochs,
            lr=lr,
            weight_decay=wd,
            channels=channels,
            dropout=dropout,
            pooling=pooling,
            label_smoothing=label_smoothing,
            norm=use_norm,
            specaug=use_specaug,
            freq_mask_max=f_mask,
            cache_dir=CACHE_DIR,
        )


if __name__ == "__main__":
    main()