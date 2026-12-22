"""
read experiment_log.json then generate visualizations automatically

Output (in report/ folder):
  report/01_comparison_table.png
  report/02_map_barchart.png
  report/03_learning_curves.png
  report/04_precision_recall_f1.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

LOG_FILE = "experiment_log.json"
REPORT_DIR = Path("report")

# color palette
PALETTE = {
    "baseline":        "#7f8c8d",
    "modified_nano":   "#3498db",
    "modified_small":  "#27ae60",
    "modified_medium": "#e74c3c",
    "tuned_medium":    "#8e44ad",
}
DEFAULT_COLORS = ["#7f8c8d", "#3498db", "#27ae60", "#e74c3c", "#8e44ad"]

FONT_TITLE = {"fontsize": 14, "fontweight": "bold", "color": "#2c3e50"}
FONT_LABEL = {"fontsize": 11, "color": "#2c3e50"}
BG_COLOR = "#f8f9fa"


def load_log() -> list:
    if not Path(LOG_FILE).exists():
        print(f"[ERROR] {LOG_FILE} not found.")
        print("  Run: python train_experiments.py  first")
        sys.exit(1)
    with open(LOG_FILE) as f:
        return json.load(f)


def log_to_df(log: list) -> pd.DataFrame:
    rows = []
    for r in log:
        m = r.get("metrics", {})
        p = r.get("params", {})
        if not m:
            continue
        rows.append({
            "name":           r["name"],
            "label":          r["label"],
            "model":          r.get("model_stem", ""),
            "optimizer":      p.get("optimizer", "SGD"),
            "lr0":            p.get("lr0", 0.01),
            "batch":          p.get("batch", 8),
            "epochs":         p.get("epochs", 50),
            "mixup":          p.get("mixup", 0.0),
            "copy_paste":     p.get("copy_paste", 0.0),
            "degrees":        p.get("degrees", 0.0),
            "best_mAP50":     m.get("best_mAP50",    0),
            "best_mAP5095":   m.get("best_mAP5095",  0),
            "best_F1":        m.get("best_F1",        0),
            "best_precision": m.get("best_precision", 0),
            "best_recall":    m.get("best_recall",    0),
            "best_epoch":     m.get("best_epoch",     0),
            "total_epochs":   m.get("total_epochs",   0),
            "train_time_min": m.get("training_time_min", 0),
        })
    return pd.DataFrame(rows)


# 1. Comparison Table Image

def plot_comparison_table(df: pd.DataFrame, save_path: Path):
    cols = ["label", "model", "optimizer", "lr0", "batch",
            "epochs", "mixup", "best_mAP50", "best_mAP5095",
            "best_F1", "best_precision", "best_recall"]
    labels = ["Experiment", "Model", "Optimizer", "lr0", "Batch",
              "Epochs", "MixUp", "mAP50 ↑", "mAP50-95 ↑",
              "F1 ↑", "Precision", "Recall"]

    tdf = df[cols].copy()
    names_col = df["name"].values

    best_map50 = tdf["best_mAP50"].max()
    best_map95 = tdf["best_mAP5095"].max()
    best_f1 = tdf["best_F1"].max()

    n_rows = len(tdf)
    n_cols = len(cols)

    fig_h = 1.2 + n_rows * 0.55
    fig, ax = plt.subplots(figsize=(18, fig_h))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")

    n_exp = len(tdf)
    subtitle = f"{n_exp} experiments"
    if "tuned_medium" in names_col:
        subtitle += "  |  ⭐ = Tuned with Ultralytics tune()"
    ax.set_title(
        f"Helmet Detection — Experiment Comparison (Track B)\n{subtitle}",
        pad=16, **{**FONT_TITLE, "fontsize": 14},
    )

    cell_text = []
    cell_colors = []

    for _, row in tdf.iterrows():
        r_text = []
        r_color = []
        for c in cols:
            v = row[c]
            if c in ("best_mAP50", "best_mAP5095", "best_F1",
                     "best_precision", "best_recall"):
                v = f"{float(v):.4f}"
            elif c in ("lr0", "mixup", "copy_paste"):
                v = str(v)
            else:
                v = str(v)
            r_text.append(v)

            if c == "best_mAP50" and float(row[c]) == best_map50:
                r_color.append("#d5f5e3")
            elif c == "best_mAP5095" and float(row[c]) == best_map95:
                r_color.append("#d5f5e3")
            elif c == "best_F1" and float(row[c]) == best_f1:
                r_color.append("#d5f5e3")
            else:
                r_color.append("white")

        cell_text.append(r_text)
        cell_colors.append(r_color)

    table = ax.table(
        cellText=cell_text,
        colLabels=labels,
        cellColours=cell_colors,
        colColours=["#2c3e50"] * n_cols,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    for j in range(n_cols):
        table[0, j].set_text_props(color="white", fontweight="bold")
        table[0, j].set_facecolor("#2c3e50")

    for i in range(1, n_rows + 1):
        row_name = names_col[i-1]
        is_tuned = (row_name == "tuned_medium")
        for j in range(n_cols):
            if is_tuned and cell_colors[i-1][j] == "white":
                table[i, j].set_facecolor("#f3e6ff")
            elif i % 2 == 0 and cell_colors[i-1][j] == "white":
                table[i, j].set_facecolor("#ecf0f1")

    ax.text(0.01, 0.02,
            "↑ higher is better  |  🟢 Green = best value  |  "
            "🟣 Purple row = Tuned model  |  "
            f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
            transform=ax.transAxes, fontsize=8, color="#7f8c8d",
            va="bottom")

    plt.tight_layout(pad=0.5)
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  [✓] Saved: {save_path}")


# 2. mAP Bar Chart

def plot_map_barchart(df: pd.DataFrame, save_path: Path):
    n = len(df)
    x = np.arange(n)
    w = 0.25

    colors_50 = [PALETTE.get(nm, "#3498db") for nm in df["name"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    bars1 = ax.bar(x - w, df["best_mAP50"],   w, label="mAP50",    color=colors_50,  edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x,     df["best_mAP5095"], w, label="mAP50-95", color="#85c1e9",  edgecolor="white", linewidth=0.5)
    bars3 = ax.bar(x + w, df["best_F1"],       w, label="F1",       color="#a9dfbf",  edgecolor="white", linewidth=0.5)

    for bar_group in [bars1, bars2, bars3]:
        for bar in bar_group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + 0.005, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8,
                    color="#2c3e50", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], fontsize=10, color="#2c3e50")
    ax.set_ylabel("Score", **FONT_LABEL)
    ax.set_ylim(0, min(df[["best_mAP50", "best_mAP5095", "best_F1"]].max().max() * 1.15, 1.05))
    ax.set_title("Model Performance Comparison — Helmet Detection", **FONT_TITLE)
    ax.legend(fontsize=10, framealpha=0.8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if len(df) > 1:
        base_map50 = float(df[df["name"] == "baseline"]["best_mAP50"].iloc[0]) \
                     if "baseline" in df["name"].values else float(df["best_mAP50"].iloc[0])
        best_map50 = float(df["best_mAP50"].max())
        delta = best_map50 - base_map50
        ax.text(0.99, 0.98,
                f"Best improvement: +{delta:.4f} mAP50",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color="#27ae60", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  [✓] Saved: {save_path}")


# 3. Learning Curves Overlay

def plot_learning_curves(log: list, save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor(BG_COLOR)

    has_data = False
    for i, r in enumerate(log):
        m = r.get("metrics", {})
        csv_path = Path(m.get("results_csv_path", ""))
        if not csv_path.exists():
            csv_path = Path(r.get("results_dir", "")) / "results.csv"
        if not csv_path.exists():
            continue

        curve_df = pd.read_csv(csv_path)
        curve_df.columns = [c.strip() for c in curve_df.columns]

        col_epoch = "epoch"
        col_map50 = "metrics/mAP50(B)"
        col_loss = "train/box_loss"

        color = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        label = r["label"]

        if col_map50 in curve_df.columns:
            has_data = True
            axes[0].plot(curve_df[col_epoch], curve_df[col_map50],
                         color=color, linewidth=2, label=label)
            best_idx = curve_df[col_map50].idxmax()
            bx = curve_df[col_epoch].iloc[best_idx]
            by = curve_df[col_map50].iloc[best_idx]
            axes[0].scatter(bx, by, color=color, s=80, zorder=5, marker="*")
            axes[0].annotate(f"{by:.3f}",
                             (bx, by), textcoords="offset points",
                             xytext=(4, 4), fontsize=7, color=color)

        if col_loss in curve_df.columns:
            axes[1].plot(curve_df[col_epoch], curve_df[col_loss],
                         color=color, linewidth=2, label=label)

    for ax, title, ylabel in [
        (axes[0], "Validation mAP50 Over Epochs ★ = best", "mAP50"),
        (axes[1], "Training Box Loss Over Epochs", "Box Loss"),
    ]:
        ax.set_facecolor(BG_COLOR)
        ax.set_title(title, **{**FONT_TITLE, "fontsize": 12})
        ax.set_xlabel("Epoch", **FONT_LABEL)
        ax.set_ylabel(ylabel, **FONT_LABEL)
        ax.legend(fontsize=9, framealpha=0.8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)

    if not has_data:
        for ax in axes:
            ax.text(0.5, 0.5, "No curve data available",
                    transform=ax.transAxes, ha="center",
                    fontsize=12, color="gray")

    fig.suptitle("Training Progress — All Experiments", y=1.01, **FONT_TITLE)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  [✓] Saved: {save_path}")


# 4. Precision / Recall / F1

def plot_prf_chart(df: pd.DataFrame, save_path: Path):
    n = len(df)
    x = np.arange(n)
    w = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    b1 = ax.bar(x - w, df["best_precision"], w, label="Precision",
                color="#5dade2", edgecolor="white")
    b2 = ax.bar(x,     df["best_recall"],    w, label="Recall",
                color="#58d68d", edgecolor="white")
    b3 = ax.bar(x + w, df["best_F1"],        w, label="F1 Score",
                color="#f0b27a", edgecolor="white")

    for bg in [b1, b2, b3]:
        for bar in bg:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + 0.005, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8,
                    color="#2c3e50", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], fontsize=10)
    ax.set_ylabel("Score", **FONT_LABEL)
    ax.set_ylim(0, 1.1)
    ax.set_title("Precision / Recall / F1 Comparison", **FONT_TITLE)
    ax.legend(fontsize=10, framealpha=0.8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"  [✓] Saved: {save_path}")



def main():
    REPORT_DIR.mkdir(exist_ok=True)

    print("\n" + "=" * 60)
    print("  GENERATE REPORT — Helmet Detection Experiments")
    print("=" * 60)

    log = load_log()
    df = log_to_df(log)

    if df.empty:
        print("[ERROR] No completed experiments in log.")
        print("  Run: python train_experiments.py  first")
        sys.exit(1)

    print(f"\n  Found {len(df)} experiments: {list(df['label'])}")
    print(f"  Output folder: {REPORT_DIR}/\n")

    paths = {
        "table":    REPORT_DIR / "01_comparison_table.png",
        "barchart": REPORT_DIR / "02_map_barchart.png",
        "curves":   REPORT_DIR / "03_learning_curves.png",
        "prf":      REPORT_DIR / "04_precision_recall_f1.png",
    }

    print("  Creating visualizations...")
    plot_comparison_table(df, paths["table"])
    plot_map_barchart(df, paths["barchart"])
    plot_learning_curves(log, paths["curves"])
    plot_prf_chart(df, paths["prf"])

    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n  {'Experiment':<24} {'mAP50':>7} {'mAP50-95':>9} {'F1':>7}")
    print("  " + "─" * 52)
    for _, row in df.iterrows():
        marker = " ⭐" if row["best_mAP50"] == df["best_mAP50"].max() else ""
        print(f"  {row['label']:<24} {row['best_mAP50']:>7.4f} "
              f"{row['best_mAP5095']:>9.4f} {row['best_F1']:>7.4f}{marker}")

    best = df.loc[df["best_mAP50"].idxmax()]
    base_row = df[df["name"] == "baseline"]
    if not base_row.empty:
        delta = best["best_mAP50"] - float(base_row["best_mAP50"].iloc[0])
        print(f"\n  Best model  : {best['label']} ({best['model']})")
        print(f"  Improvement : +{delta:.4f} mAP50 vs baseline")

    print(f"\n  Charts saved to: {REPORT_DIR}/")
    print()


if __name__ == "__main__":
    main()
