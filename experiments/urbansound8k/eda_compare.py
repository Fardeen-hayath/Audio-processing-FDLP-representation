"""Exploratory Data Analysis comparing ESC-50 and UrbanSound8K."""

import argparse
import json
import os
import numpy as np
import pandas as pd
import soundfile as sf


def inspect_esc50(esc_root: str) -> dict:
    meta_path = os.path.join(esc_root, "meta", "esc50.csv")
    audio_dir = os.path.join(esc_root, "audio")
    df = pd.read_csv(meta_path)

    durations, srs, channels, rms_vals = [], [], [], []
    for fname in df["filename"]:
        fpath = os.path.join(audio_dir, fname)
        info = sf.info(fpath)
        durations.append(info.duration)
        srs.append(info.samplerate)
        channels.append(info.channels)
        wav, _ = sf.read(fpath, dtype="float32")
        rms_vals.append(float(np.sqrt(np.mean(wav ** 2))))

    df["duration"] = durations
    df["sr"] = srs
    df["channels"] = channels
    df["rms"] = rms_vals

    class_counts = df["category"].value_counts()
    return {
        "dataset": "ESC-50",
        "total_clips": int(len(df)),
        "num_classes": int(df["target"].nunique()),
        "num_folds": int(df["fold"].nunique()),
        "fold_distribution": df["fold"].value_counts().sort_index().to_dict(),
        "class_count_min": int(class_counts.min()),
        "class_count_max": int(class_counts.max()),
        "duration_min_sec": round(float(df["duration"].min()), 4),
        "duration_median_sec": round(float(df["duration"].median()), 4),
        "duration_max_sec": round(float(df["duration"].max()), 4),
        "sample_rates": df["sr"].value_counts().to_dict(),
        "channel_counts": df["channels"].value_counts().to_dict(),
        "rms_mean": round(float(df["rms"].mean()), 5),
        "rms_std": round(float(df["rms"].std()), 5),
    }


def inspect_us8k(us8k_root: str) -> tuple[dict, pd.DataFrame]:
    meta_path = os.path.join(us8k_root, "metadata", "UrbanSound8K.csv")
    df = pd.read_csv(meta_path)

    durations, srs, channels, rms_vals = [], [], [], []
    for row in df.itertuples(index=False):
        fpath = os.path.join(us8k_root, "audio", f"fold{row.fold}", row.slice_file_name)
        info = sf.info(fpath)
        durations.append(info.duration)
        srs.append(info.samplerate)
        channels.append(info.channels)
        wav, _ = sf.read(fpath, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        rms_vals.append(float(np.sqrt(np.mean(wav ** 2))))

    df["duration"] = durations
    df["sr"] = srs
    df["channels"] = channels
    df["rms"] = rms_vals

    class_summary = (
        df.groupby(["classID", "class"])
        .agg(
            clips=("slice_file_name", "count"),
            pct_total=("slice_file_name", lambda s: round(100.0 * len(s) / len(df), 2)),
            dur_mean=("duration", lambda s: round(float(s.mean()), 3)),
            dur_lt_4s_pct=("duration", lambda s: round(100.0 * float((s < 3.99).mean()), 1)),
            rms_mean=("rms", lambda s: round(float(s.mean()), 5)),
        )
        .reset_index()
        .sort_values("classID")
    )

    summary = {
        "dataset": "UrbanSound8K",
        "total_clips": int(len(df)),
        "num_classes": int(df["classID"].nunique()),
        "num_folds": int(df["fold"].nunique()),
        "fold_distribution": df["fold"].value_counts().sort_index().to_dict(),
        "class_count_min": int(class_summary["clips"].min()),
        "class_count_max": int(class_summary["clips"].max()),
        "duration_min_sec": round(float(df["duration"].min()), 4),
        "duration_median_sec": round(float(df["duration"].median()), 4),
        "duration_max_sec": round(float(df["duration"].max()), 4),
        "clips_shorter_than_4s": int((df["duration"] < 3.99).sum()),
        "sample_rates": df["sr"].value_counts().to_dict(),
        "channel_counts": df["channels"].value_counts().to_dict(),
        "rms_mean": round(float(df["rms"].mean()), 5),
        "rms_std": round(float(df["rms"].std()), 5),
    }
    return summary, class_summary


def main():
    parser = argparse.ArgumentParser(description="Compare ESC-50 and UrbanSound8K statistics.")
    parser.add_argument("--esc50-dir", type=str, default="experiments/esc50/data/ESC-50-master")
    parser.add_argument("--us8k-dir", type=str, default="experiments/urbansound8k/data/UrbanSound8K")
    parser.add_argument("--out-dir", type=str, default="experiments/urbansound8k/results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report = {}

    if os.path.exists(args.esc50_dir):
        report["esc50"] = inspect_esc50(args.esc50_dir)
        print("=== ESC-50 Summary ===")
        print(json.dumps(report["esc50"], indent=2))

    if os.path.exists(args.us8k_dir):
        us8k_summary, us8k_classes = inspect_us8k(args.us8k_dir)
        report["urbansound8k"] = us8k_summary
        print("\n=== UrbanSound8K Summary ===")
        print(json.dumps(us8k_summary, indent=2))
        print("\n=== UrbanSound8K Per-Class Breakdown ===")
        print(us8k_classes.to_string(index=False))
        us8k_classes.to_csv(os.path.join(args.out_dir, "us8k_class_eda.csv"), index=False)

    out_json = os.path.join(args.out_dir, "eda_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved EDA report -> {out_json}")


if __name__ == "__main__":
    main()