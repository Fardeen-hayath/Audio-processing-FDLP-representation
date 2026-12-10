"""Generate publication-ready comparison plots and summary tables from logged FDLP/Log-Mel runs."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "report_figures"


def _load_records(json_path: Path, csv_path: Path, dataset_name: str) -> pd.DataFrame:
    df = pd.DataFrame()
    if json_path.is_file() and json_path.stat().st_size > 0:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data:
            df = pd.DataFrame(data)
    elif csv_path.is_file() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)

    if not df.empty:
        df["dataset"] = dataset_name
        if "esc10_only" not in df.columns:
            df["esc10_only"] = False
    return df


def load_all_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    esc_clean = _load_records(
        REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log.json",
        REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log.csv",
        "esc50",
    )
    rav_clean = _load_records(
        REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech.json",
        REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech.csv",
        "ravdess",
    )
    clean_df = pd.concat([esc_clean, rav_clean], ignore_index=True)

    esc_noisy = _load_records(
        REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log_noisy.json",
        REPO_ROOT / "experiments" / "esc50" / "results" / "experiment_log_noisy.csv",
        "esc50",
    )
    rav_noisy = _load_records(
        REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech_noisy.json",
        REPO_ROOT / "experiments" / "ravdess" / "results" / "experiment_log_speech_noisy.csv",
        "ravdess",
    )
    noisy_df = pd.concat([esc_noisy, rav_noisy], ignore_index=True)
    return clean_df, noisy_df


def plot_clean_vs_degraded(clean_df: pd.DataFrame, noisy_df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart comparing Log-Mel, FDLP, and Gated Fusion across Clean, Noise, and Reverb."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    datasets = [("esc50", "ESC-50 (50 Environmental Classes)"), ("ravdess", "RAVDESS (8 Speech Emotions)")]
    conditions = [
        ("clean", "Clean"),
        ("reverb_rt60_0.6s", "Reverb\n(RT60=0.6s)"),
        ("white", "White Noise\n(10 dB)"),
    ]
    modes = [
        ("mel", "Log-Mel", "#2563eb"),
        ("fdlp", "FDLP", "#ea580c"),
        ("fusion", "Gated Fusion", "#059669"),
    ]

    for ax, (ds, title) in zip(axes, datasets):
        ds_clean = clean_df[(clean_df["dataset"] == ds) & (~clean_df["esc10_only"].fillna(False).astype(bool))] if not clean_df.empty else pd.DataFrame()
        ds_noisy = noisy_df[noisy_df["dataset"] == ds] if not noisy_df.empty else pd.DataFrame()

        x = np.arange(len(conditions))
        width = 0.25

        for idx, (mode, label, color) in enumerate(modes):
            means, stds = [], []
            for cond_key, _ in conditions:
                if cond_key == "clean":
                    sub = ds_clean[ds_clean["mode"] == mode] if not ds_clean.empty else pd.DataFrame()
                    if not sub.empty and "nbands" in sub.columns and (sub["nbands"] == 36).any():
                        sub = sub[sub["nbands"] == 36]
                    best = sub.sort_values("mean_acc", ascending=False).iloc[0] if not sub.empty else None
                else:
                    sub = ds_noisy[(ds_noisy["mode"] == mode) & (ds_noisy["noise_type"] == cond_key)] if not ds_noisy.empty else pd.DataFrame()
                    best = sub.sort_values("mean_acc", ascending=False).iloc[0] if not sub.empty else None

                means.append(float(best["mean_acc"]) if best is not None else 0.0)
                stds.append(float(best["std_acc"]) if best is not None else 0.0)

            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=label,
                color=color,
                edgecolor="black",
                linewidth=0.6,
                alpha=0.92,
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5, fontweight="bold")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in conditions], fontsize=10)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("5-Fold Mean Accuracy (%)", fontsize=10.5)
    axes[1].legend(loc="upper right", frameon=True, fontsize=9.5)
    fig.suptitle("Clean vs. Mismatched Acoustic Degradation (nbands=36, 2D CNN)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_clean_vs_degraded_accuracy.png", dpi=300)
    plt.close(fig)


def plot_fold_stability_and_f1(noisy_df: pd.DataFrame, out_dir: Path) -> None:
    """Boxplot of 5-fold validation accuracies + Macro F1 comparison under 10 dB noise & 0.6s reverb."""
    if noisy_df.empty or "fold_accs" not in noisy_df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    panels = [
        ("esc50", "ESC-50 Degraded Fold Distribution"),
        ("ravdess", "RAVDESS Degraded Fold Distribution"),
    ]
    order = [
        ("reverb_rt60_0.6s", "mel", "Reverb\nMel", "#2563eb"),
        ("reverb_rt60_0.6s", "fdlp", "Reverb\nFDLP", "#ea580c"),
        ("reverb_rt60_0.6s", "fusion", "Reverb\nFusion", "#059669"),
        ("white", "mel", "10dB\nMel", "#60a5fa"),
        ("white", "fdlp", "10dB\nFDLP", "#fb923c"),
        ("white", "fusion", "10dB\nFusion", "#34d399"),
    ]

    for ax, (ds, title) in zip(axes, panels):
        sub = noisy_df[noisy_df["dataset"] == ds]
        box_data, labels, colors = [], [], []
        for cond, mode, lbl, col in order:
            row = sub[(sub["noise_type"] == cond) & (sub["mode"] == mode)]
            if row.empty:
                continue
            folds = row.iloc[0]["fold_accs"]
            if isinstance(folds, str):
                folds = json.loads(folds)
            box_data.append(folds)
            labels.append(lbl)
            colors.append(col)

        if not box_data:
            continue

        bp = ax.boxplot(box_data, patch_artist=True, tick_labels=labels, widths=0.52)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        for i, vals in enumerate(box_data, start=1):
            ax.scatter(np.repeat(i, len(vals)), vals, color="black", s=18, zorder=3, alpha=0.8)

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylim(15, 78)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Fold Validation Accuracy (%)", fontsize=10.5)
    fig.suptitle("Cross-Fold Stability Across Acoustic Degradations", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_fold_stability_boxplot.png", dpi=300)
    plt.close(fig)


def plot_subband_scaling(clean_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot clean accuracy vs. sub-band resolution (nbands) if multi-band runs exist."""
    if clean_df.empty or "nbands" not in clean_df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (ds, title) in zip(axes, [("esc50", "ESC-50 Sub-Band Resolution"), ("ravdess", "RAVDESS Sub-Band Resolution")]):
        sub = clean_df[(clean_df["dataset"] == ds) & (clean_df.get("esc10_only", False) == False)]
        for mode, label, color, marker in [("mel", "Log-Mel", "#2563eb", "o"), ("fdlp", "FDLP", "#ea580c", "s")]:
            msub = sub[sub["mode"] == mode]
            if msub.empty:
                continue
            grouped = msub.groupby("nbands", as_index=False)["mean_acc"].max().sort_values("nbands")
            ax.plot(grouped["nbands"], grouped["mean_acc"], marker=marker, linewidth=2, markersize=6, color=color, label=label)
            for _, r in grouped.iterrows():
                ax.annotate(f"{r['mean_acc']:.1f}%", (r["nbands"], r["mean_acc"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Mel Sub-Bands (nbands)", fontsize=10)
        ax.set_ylim(45, 92)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Best 5-Fold Accuracy (%)", fontsize=10.5)
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle("Clean Classification Accuracy vs. Sub-Band Decomposition Count", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_subband_scaling.png", dpi=300)
    plt.close(fig)


def export_summary_table(clean_df: pd.DataFrame, noisy_df: pd.DataFrame, out_dir: Path) -> None:
    rows = []
    for ds in ("esc50", "ravdess"):
        c_sub = clean_df[(clean_df["dataset"] == ds) & (~clean_df["esc10_only"].fillna(False).astype(bool))] if not clean_df.empty else pd.DataFrame()
        for mode in ("mel", "fdlp", "fusion"):
            m_sub = c_sub[c_sub["mode"] == mode] if not c_sub.empty else pd.DataFrame()
            if not m_sub.empty:
                best = m_sub.sort_values("mean_acc", ascending=False).iloc[0]
                rows.append({
                    "dataset": ds.upper(),
                    "condition": "clean",
                    "mode": mode,
                    "nbands": int(best["nbands"]) if pd.notna(best.get("nbands")) else 36,
                    "mean_acc": round(float(best["mean_acc"]), 2),
                    "std_acc": round(float(best["std_acc"]), 2),
                    "mean_f1": round(float(best.get("mean_f1", np.nan)), 2),
                    "delta_vs_clean_pp": 0.0,
                })

        n_sub = noisy_df[noisy_df["dataset"] == ds] if not noisy_df.empty else pd.DataFrame()
        for _, r in n_sub.iterrows():
            rows.append({
                "dataset": ds.upper(),
                "condition": r["noise_type"],
                "mode": r["mode"],
                "nbands": int(r["nbands"]) if pd.notna(r.get("nbands")) else 36,
                "mean_acc": round(float(r["mean_acc"]), 2),
                "std_acc": round(float(r["std_acc"]), 2),
                "mean_f1": round(float(r.get("mean_f1", np.nan)), 2),
                "delta_vs_clean_pp": round(float(r["acc_delta_vs_clean"]), 2) if pd.notna(r.get("acc_delta_vs_clean")) else None,
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "benchmark_summary_table.csv", index=False)
    print("\n=== Consolidated Benchmark Summary ===")
    print(summary_df.to_string(index=False))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_df, noisy_df = load_all_logs()
    if clean_df.empty and noisy_df.empty:
        raise FileNotFoundError("No experiment logs found under experiments/*/results/.")

    plot_clean_vs_degraded(clean_df, noisy_df, OUT_DIR)
    plot_fold_stability_and_f1(noisy_df, OUT_DIR)
    plot_subband_scaling(clean_df, OUT_DIR)
    export_summary_table(clean_df, noisy_df, OUT_DIR)
    print(f"\nSaved all figures and summary CSV to: {OUT_DIR}")


if __name__ == "__main__":
    main()