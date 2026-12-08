"""Compare the best logged Log-Mel and FDLP runs for ESC-50 and RAVDESS."""

import argparse
import os
from typing import Optional, Sequence

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_top_runs(csv_path: str) -> Optional[dict]:
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    if "esc10_only" in df.columns:
        df = df[df["esc10_only"].fillna(False) == False]

    summary = {}
    for mode in ["mel", "fdlp"]:
        sub = df[df["mode"] == mode]
        if not sub.empty:
            best = sub.sort_values(by=["mean_acc", "std_acc"], ascending=[False, True]).iloc[0]
            summary[mode] = best
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--esc50-log",
        default=os.path.join(BASE_DIR, "esc50", "results", "experiment_log.csv"),
        help="ESC-50 results CSV.",
    )
    parser.add_argument(
        "--ravdess-log",
        default=os.path.join(BASE_DIR, "ravdess", "results", "experiment_log_speech.csv"),
        help="RAVDESS results CSV.",
    )
    args = parser.parse_args(argv)
    logs = {
        "ESC-50 (50-class Environmental)": args.esc50_log,
        "RAVDESS (8-class Speech Emotion)": args.ravdess_log,
    }

    rows = []
    for dataset_name, path in logs.items():
        res = get_top_runs(path)
        if not res:
            print(f"[Skipping] Could not find log for {dataset_name} at {path}")
            continue

        mel = res.get("mel")
        fdlp = res.get("fdlp")

        mel_str = f"{mel['mean_acc']:.2f}% ± {mel['std_acc']:.2f}%" if mel is not None else "N/A"
        fdlp_str = f"{fdlp['mean_acc']:.2f}% ± {fdlp['std_acc']:.2f}%" if fdlp is not None else "N/A"

        if mel is not None and fdlp is not None:
            gap = mel["mean_acc"] - fdlp["mean_acc"]
            gap_str = f"{gap:+.2f}%"
        else:
            gap_str = "N/A"

        rows.append({
            "Dataset": dataset_name,
            "Best Log-Mel": mel_str,
            "Mel Config": mel["exp_name"] if mel is not None else "-",
            "Best FDLP": fdlp_str,
            "FDLP Config": fdlp["exp_name"] if fdlp is not None else "-",
            "Gap (Mel - FDLP)": gap_str,
        })

    if rows:
        out_df = pd.DataFrame(rows)
        print("\n=== TOP BENCHMARK COMPARISON (ESC-50 vs. RAVDESS) ===\n")
        print(out_df.to_string(index=False))
        print()


if __name__ == "__main__":
    main()