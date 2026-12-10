"""Train the existing RAVDESS Log-Mel/FDLP 2D-CNN parameter sweeps (clean & noisy)."""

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
from sklearn.metrics import f1_score

# ==============================================================================
# 1. SWEEP SETTINGS (Anchored to script directory; per-config tunables)
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
USE_ESC10_ONLY = False
BATCH_SIZE = 32
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

LOG_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech.csv")
LOG_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech.json")
LOG_NOISY_CSV = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.csv")
LOG_NOISY_JSON = os.path.join(RESULTS_DIR, "experiment_log_speech_noisy.json")

REP_LABELS = {
    "mel": "Log-Mel (2D CNN)",
    "fdlp": "FDLP (2D CNN)",
    "fusion": "Log-Mel + FDLP Fusion (2D CNN)",
}

# Tuple format for each entry in RAVDESS CONFIGS (12 elements):
#   (sweep_tag, modes, epochs, lr, weight_decay, channels, dropout,
#    pooling, label_smoothing, use_norm, use_specaug, freq_mask_max)
#
# What each field in the tuple does:
#   1. sweep_tag (str): Base prefix used to identify the run in experiment logs.
#   2. modes (tuple[str, ...]): Input feature streams to run (e.g., ("mel",) or
#        ("fdlp",)).
#   3. epochs (int): Number of training epochs per speaker-disjoint fold.
#   4. lr (float): Learning rate passed to AdamW with cosine annealing schedule.
#   5. weight_decay (float): Weight decay penalty in AdamW for regularization.
#   6. channels (tuple[int, ...]): Channel sizes across the 2D CNN convolutional
#        blocks (e.g., (64, 128, 256, 512)).
#   7. dropout (float): Dropout rate in the classifier head prior to logits.
#   8. pooling (str): Feature aggregation over time/frequency ("avg", "max", or
#        "avg+max").
#   9. label_smoothing (float): CrossEntropyLoss label smoothing value.
#  10. use_norm (bool): Whether to apply train-split mean/variance normalization
#        and clipping before feeding features to the network.
#  11. use_specaug (bool): Enables or disables SpecAugment masking during
#        training.
#  12. freq_mask_max (int): Maximum frequency mask width when use_specaug is
#        enabled.
CONFIGS = [
    # --- RAVDESS: Log-Mel (baseline -> avg+max without LS -> avg+max with LS at do=0.45 & 0.42) ---
    ("ravdess_mel_e80_do45_avg_ls0",       ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg",     0.0,  True, False, 4),
    ("ravdess_mel_e80_do45_avgmax_ls0",    ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.0,  True, False, 4),
    ("ravdess_mel_e80_do45_avgmax_ls005",  ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.45, "avg+max", 0.05, True, False, 4),
    ("ravdess_mel_e80_do42_avgmax_ls005",  ("mel",),  80, 1e-3, 5e-4, (64, 128, 256, 512), 0.42, "avg+max", 0.05, True, False, 4),

    # --- RAVDESS: FDLP (80-ep avg baseline -> avg+max without LS -> avg+max with LS) ---
    ("ravdess_fdlp_e80_do35_avg_ls0",      ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg",     0.0,  True, False, 4),
    ("ravdess_fdlp_e80_do35_avgmax_ls0",   ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.0,  True, False, 4),
    ("ravdess_fdlp_e80_do35_avgmax_ls005", ("fdlp",), 80, 1e-3, 1e-4, (64, 128, 256, 512), 0.35, "avg+max", 0.05, True, False, 4),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. DATA, NORMALIZATION, AUGMENTATION & TUNABLE MODELS
# ==============================================================================
def load_dataset_meta(cache_dir=CACHE_DIR):
    y_path = os.path.join(cache_dir, "y.npy")
    folds_path = os.path.join(cache_dir, "folds.npy")
    if os.path.exists(y_path) and os.path.exists(folds_path):
        y_arr = np.load(y_path, mmap_mode="r")
        folds_arr = np.load(folds_path, mmap_mode="r")
    else:
        raise FileNotFoundError(
            f"RAVDESS label/fold cache missing under {cache_dir}. Run "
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
    tr = np.asarray(x_tr, dtype=np.float32)
    te = np.asarray(x_te, dtype=np.float32)
    np.nan_to_num(tr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.nan_to_num(te, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if not use_norm:
        return (
            np.clip(tr, -65000.0, 65000.0).astype(out_dtype),
            np.clip(te, -65000.0, 65000.0).astype(out_dtype),
        )
    if use_norm == "per_band":
        tr_mean = tr.mean(axis=3, keepdims=True)
        tr_std = tr.std(axis=3, keepdims=True)
        tr_std = np.where(tr_std < 1e-6, 1.0, tr_std)
        te_mean = te.mean(axis=3, keepdims=True)
        te_std = te.std(axis=3, keepdims=True)
        te_std = np.where(te_std < 1e-6, 1.0, te_std)
        tr = np.clip((tr - tr_mean) / tr_std, -clip_val, clip_val).astype(out_dtype)
        te = np.clip((te - te_mean) / te_std, -clip_val, clip_val).astype(out_dtype)
        return tr, te
    mean = tr.mean(axis=(0, 2, 3), keepdims=True)
    std = tr.std(axis=(0, 2, 3), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    tr = np.clip((tr - mean) / std, -clip_val, clip_val).astype(out_dtype)
    te = np.clip((te - mean) / std, -clip_val, clip_val).astype(out_dtype)
    return tr, te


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


class TunableBiGRU(nn.Module):
    def __init__(self, in_channels, nbands, num_classes, hidden_size=128, num_layers=2, dropout=0.35):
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

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.reshape(b, c * h, w).transpose(1, 2)
        gru_out, _ = self.gru(seq)
        weights = torch.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(weights * gru_out, dim=1)
        return self.head(context)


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
# 3. FOLD LOOP & CLEAN/NOISY LOGGING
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
    best_f1 = 0.0
    best_train_acc = 0.0
    pbar = tqdm(range(epochs), desc=desc, leave=True)

    for _ in pbar:
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        train_correct = 0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            bx = X_tr_gpu[idx].float()
            by = y_tr_gpu[idx]
            if use_specaug:
                bx = spec_augment_batch(bx, enabled=True, freq_mask_max=freq_mask_max)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_correct += (logits.argmax(dim=1) == by).sum().item()
        scheduler.step()

        train_acc = 100.0 * train_correct / max(n_train, 1)

        model.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for start in range(0, n_test, BATCH_SIZE):
                bx_te = X_te_gpu[start : start + BATCH_SIZE].float()
                by_te = y_te_gpu[start : start + BATCH_SIZE]
                preds_all.append(model(bx_te).argmax(dim=1).cpu().numpy())
                targets_all.append(by_te.cpu().numpy())

        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(targets_all)
        val_acc = 100.0 * float(np.mean(y_pred == y_true))
        val_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if val_acc > best_acc:
            best_acc = val_acc
            best_f1 = val_f1
            best_train_acc = train_acc
        pbar.set_postfix(tr=f"{train_acc:.1f}%", val=f"{val_acc:.1f}%", best=f"{best_acc:.1f}%")

    del optimizer, scheduler
    return best_acc, best_f1, best_train_acc


def lookup_clean_baseline_acc(clean_exp_name, mode, clean_csv=LOG_CSV):
    """Look up mean_acc from the clean speech log to compute acc_delta_vs_clean."""
    if not clean_exp_name or not os.path.exists(clean_csv):
        return None
    df = pd.read_csv(clean_csv)
    if "exp_name" not in df.columns or "mode" not in df.columns:
        return None
    match = df[(df["exp_name"] == clean_exp_name) & (df["mode"] == mode)]
    if match.empty:
        return None
    return float(match.iloc[-1]["mean_acc"])


def append_records(new_recs, log_csv=LOG_CSV, log_json=LOG_JSON):
    os.makedirs(os.path.dirname(log_csv), exist_ok=True)
    existing = []
    if os.path.exists(log_json) and os.path.getsize(log_json) > 0:
        with open(log_json, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing.extend(new_recs)
    with open(log_json, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    df = pd.DataFrame(existing)
    df.to_csv(log_csv, index=False)
    return df


def run_experiment(
    exp_name=None,
    sweep_tag="ravdess_sweep",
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
    test_cache_dir=None,
    nbands=None,
    arch="cnn2d",
    gru_hidden=128,
    gru_layers=2,
    condition="clean",
    noise_type=None,
    snr_db=None,
    clean_baseline_exp=None,
    log_csv=None,
    log_json=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The RAVDESS sweep requires a CUDA-enabled PyTorch install and GPU. "
            "Feature preparation and the FDLP smoke test can run on CPU."
        )
    global DEVICE
    DEVICE = torch.device("cuda")

    if arch not in {"cnn2d", "bigru"}:
        raise ValueError(f"Unsupported arch: {arch!r}")

    # Infer noisy condition automatically if noise_type or snr_db is provided
    if condition == "clean" and (noise_type is not None or snr_db is not None):
        condition = "clean_train_noisy_test" if test_cache_dir is not None else "noisy_train_test"

    is_noisy = (condition != "clean") or (noise_type is not None) or (snr_db is not None)
    target_csv = log_csv or (LOG_NOISY_CSV if is_noisy else LOG_CSV)
    target_json = log_json or (LOG_NOISY_JSON if is_noisy else LOG_JSON)

    resolved_train_cache = os.fspath(cache_dir) if cache_dir is not None else CACHE_DIR
    resolved_test_cache = os.fspath(test_cache_dir) if test_cache_dir is not None else resolved_train_cache

    target_modes = (mode,) if mode is not None else tuple(modes)
    channels = tuple(channels)

    valid_idx, y_sub, folds_sub, num_classes = load_dataset_meta(resolved_train_cache)
    needed_arrays = {"mel", "fdlp"} if "fusion" in target_modes else set(target_modes)

    tr_src_map = {}
    te_src_map = {}
    for m in needed_arrays:
        tr_path = os.path.join(resolved_train_cache, f"X_{m}.npy")
        if not os.path.exists(tr_path):
            raise FileNotFoundError(f"Missing train feature array: {tr_path}")
        tr_src_map[m] = np.load(tr_path, mmap_mode="r")

        te_path = os.path.join(resolved_test_cache, f"X_{m}.npy")
        if not os.path.exists(te_path):
            raise FileNotFoundError(f"Missing test feature array: {te_path}")
        te_src_map[m] = tr_src_map[m] if te_path == tr_path else np.load(te_path, mmap_mode="r")

    inferred_nbands = nbands
    if inferred_nbands is None and tr_src_map:
        first_arr = next(iter(tr_src_map.values()))
        if first_arr.ndim >= 3:
            inferred_nbands = int(first_arr.shape[-2])

    norm_tag = norm if isinstance(norm, str) else int(norm)
    arch_tag = f"bigru-h{gru_hidden}x{gru_layers}" if arch == "bigru" else f"ch{'-'.join(map(str, channels))}_pool-{pooling}"
    noise_suffix = ""
    if is_noisy:
        n_tag = noise_type or "noisy"
        s_tag = f"_{int(snr_db) if float(snr_db).is_integer() else snr_db}dB" if snr_db is not None else ""
        noise_suffix = f"_{n_tag}{s_tag}"

    base_name = exp_name or (
        f"{sweep_tag}_{arch_tag}_do{dropout}"
        f"_ls{label_smoothing}_norm{norm_tag}{noise_suffix}"
    )

    unique_folds = np.sort(np.unique(folds_sub))
    batch_recs = []

    for m in target_modes:
        if m not in REP_LABELS:
            raise ValueError(f"Unsupported RAVDESS mode: {m!r}")
        if m == "fusion" and arch != "cnn2d":
            raise ValueError("Fusion mode is currently supported only with arch='cnn2d'.")

        rep_label = REP_LABELS[m].replace("2D CNN", "BiGRU") if arch == "bigru" else REP_LABELS[m]
        run_name = base_name if len(target_modes) == 1 else f"{base_name}_{m}"
        t0 = time.time()
        fold_accs = []
        fold_f1s = []
        fold_train_accs = []

        for fold in unique_folds:
            tr_mask = folds_sub != fold
            te_mask = folds_sub == fold
            tr_i, te_i = valid_idx[tr_mask], valid_idx[te_mask]

            if m == "fusion":
                mel_tr, mel_te = standardize_fold_pair(
                    _to_nchw(tr_src_map["mel"][tr_i]),
                    _to_nchw(te_src_map["mel"][te_i]),
                    use_norm=norm,
                )
                fdlp_tr, fdlp_te = standardize_fold_pair(
                    _to_nchw(tr_src_map["fdlp"][tr_i]),
                    _to_nchw(te_src_map["fdlp"][te_i]),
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
                    _to_nchw(tr_src_map[m][tr_i]),
                    _to_nchw(te_src_map[m][te_i]),
                    use_norm=norm,
                )
                if arch == "bigru":
                    model = TunableBiGRU(
                        in_channels=x_tr.shape[1],
                        nbands=x_tr.shape[2],
                        num_classes=num_classes,
                        hidden_size=gru_hidden,
                        num_layers=gru_layers,
                        dropout=dropout,
                    ).to(DEVICE)
                else:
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

            best_acc, best_f1, best_train_acc = run_one_fold(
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
                freq_mask_max=freq_mask_max,
                label_smoothing=label_smoothing,
            )
            fold_accs.append(round(best_acc, 4))
            fold_f1s.append(round(best_f1, 4))
            fold_train_accs.append(round(best_train_acc, 4))

            del model, X_tr_g, X_te_g, y_tr_g, y_te_g
            gc.collect()
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        elapsed = round(time.time() - t0, 2)
        mean_acc = round(float(np.mean(fold_accs)), 4)
        std_acc = round(float(np.std(fold_accs)), 4)
        mean_f1 = round(float(np.mean(fold_f1s)), 4)
        mean_train_acc = round(float(np.mean(fold_train_accs)), 4)

        clean_acc = lookup_clean_baseline_acc(clean_baseline_exp, m) if is_noisy else None
        acc_delta = round(mean_acc - clean_acc, 4) if clean_acc is not None else None
        delta_str = f" | Delta vs Clean: {acc_delta:+.2f} pp" if acc_delta is not None else ""

        print(
            f"[{run_name}] ({condition}) {rep_label}: "
            f"Acc {mean_acc:.2f}% +/- {std_acc:.2f}%{delta_str} | Macro F1 {mean_f1:.2f}% ({elapsed}s)"
        )

        rec = {
            "dataset": "ravdess",
            "condition": condition,
            "noise_type": noise_type,
            "snr_db": snr_db,
            "exp_name": run_name,
            "representation": rep_label,
            "arch": arch,
            "mode": m,
            "fusion_type": fusion_type if m == "fusion" else None,
            "nbands": inferred_nbands,
            "cache_dir": resolved_train_cache,
            "test_cache_dir": resolved_test_cache if resolved_test_cache != resolved_train_cache else None,
            "mean_acc": mean_acc,
            "std_acc": std_acc,
            "acc_delta_vs_clean": acc_delta,
            "mean_f1": mean_f1,
            "mean_train_acc": mean_train_acc,
            "elapsed_sec": elapsed,
            "fold_accs": fold_accs,
            "fold_f1s": fold_f1s,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "lr": lr,
            "weight_decay": weight_decay if weight_decay is not None else 1e-4,
            "channels": f"BiGRU({gru_hidden}x{gru_layers})" if arch == "bigru" else str(channels),
            "dropout": dropout,
            "pooling": "attention" if arch == "bigru" else pooling,
            "label_smoothing": label_smoothing,
            "norm": norm,
            "specaug": specaug,
            "freq_mask_max": freq_mask_max,
            "esc10_only": USE_ESC10_ONLY,
            "clean_baseline_exp": clean_baseline_exp,
        }
        batch_recs.append(rec)

    df_all = append_records(batch_recs, log_csv=target_csv, log_json=target_json)
    print(f"Saved {len(batch_recs)} runs -> {target_csv} (total rows: {len(df_all)})\n")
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