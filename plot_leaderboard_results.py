"""
Plot leaderboard results from results_leaderboard.csv.

This script creates multiple plots in a separate file so you can visualize
model performance without modifying training code.

Usage:
    python plot_leaderboard_results.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "results_leaderboard.csv")
OUT_DIR = os.path.join(BASE_DIR, "results_plots_from_csv")


def ensure_output_dir():
    os.makedirs(OUT_DIR, exist_ok=True)


def load_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    required_cols = ["Config", "Model", "Accuracy", "F1", "ROC-AUC", "CV Score"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Ensure numeric columns are treated as numbers.
    for col in ["Accuracy", "F1", "ROC-AUC", "CV Score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Accuracy", "F1", "ROC-AUC", "CV Score"]).copy()
    return df


def save_top_f1_bar(df):
    d = df.sort_values("F1", ascending=False).head(15).copy()
    d["Label"] = d["Config"] + " | " + d["Model"]

    plt.figure(figsize=(12, 7))
    plt.barh(d["Label"][::-1], d["F1"][::-1], color="#1f77b4")
    plt.xlabel("F1 Score")
    plt.ylabel("Configuration | Model")
    plt.title("Top 15 Results by F1 Score")
    plt.xlim(0, 1.0)
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "top15_f1_bar.png")
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_model_comparison(df):
    d = (
        df.groupby("Model", as_index=False)
        .agg({"Accuracy": "mean", "F1": "mean", "ROC-AUC": "mean", "CV Score": "mean"})
        .sort_values("F1", ascending=False)
    )

    x = range(len(d))
    width = 0.2

    plt.figure(figsize=(11, 6))
    plt.bar([i - 1.5 * width for i in x], d["Accuracy"], width=width, label="Accuracy")
    plt.bar([i - 0.5 * width for i in x], d["F1"], width=width, label="F1")
    plt.bar([i + 0.5 * width for i in x], d["ROC-AUC"], width=width, label="ROC-AUC")
    plt.bar([i + 1.5 * width for i in x], d["CV Score"], width=width, label="CV Score")

    plt.xticks(list(x), d["Model"])
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Average Metrics by Model")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "model_average_metrics.png")
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_config_comparison(df):
    d = (
        df.groupby("Config", as_index=False)
        .agg({"Accuracy": "mean", "F1": "mean", "ROC-AUC": "mean", "CV Score": "mean"})
        .sort_values("F1", ascending=False)
    )

    x = range(len(d))
    width = 0.2

    plt.figure(figsize=(11, 6))
    plt.bar([i - 1.5 * width for i in x], d["Accuracy"], width=width, label="Accuracy")
    plt.bar([i - 0.5 * width for i in x], d["F1"], width=width, label="F1")
    plt.bar([i + 0.5 * width for i in x], d["ROC-AUC"], width=width, label="ROC-AUC")
    plt.bar([i + 1.5 * width for i in x], d["CV Score"], width=width, label="CV Score")

    plt.xticks(list(x), d["Config"])
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Average Metrics by Segment Configuration")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "config_average_metrics.png")
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_scatter(df):
    plt.figure(figsize=(8, 6))
    plt.scatter(df["ROC-AUC"], df["F1"], alpha=0.8)

    # Label top points by F1 so the chart is readable.
    top = df.sort_values("F1", ascending=False).head(8)
    for _, row in top.iterrows():
        lbl = f"{row['Config']}-{row['Model']}"
        plt.annotate(lbl, (row["ROC-AUC"], row["F1"]), fontsize=8, xytext=(4, 3), textcoords="offset points")

    plt.xlabel("ROC-AUC")
    plt.ylabel("F1 Score")
    plt.title("ROC-AUC vs F1 (All Leaderboard Entries)")
    plt.xlim(0.5, 1.0)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "roc_auc_vs_f1_scatter.png")
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def main():
    ensure_output_dir()
    df = load_data()

    out_files = []
    out_files.append(save_top_f1_bar(df))
    out_files.append(save_model_comparison(df))
    out_files.append(save_config_comparison(df))
    out_files.append(save_scatter(df))

    print("Plots created successfully:")
    for p in out_files:
        print(f"- {p}")


if __name__ == "__main__":
    main()
