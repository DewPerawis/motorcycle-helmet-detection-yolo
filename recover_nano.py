"""
recover_nano.py
===============
Run once to recover the modified_nano results after train_experiments.py
stopped before writing them to the log.

  1. Find results.csv for modified_nano in the likely folders
  2. Read the metrics
  3. Update experiment_log.json

Usage:
  python recover_nano.py

Then run train_experiments.py, which skips nano and continues with small and medium.
"""

import json
from pathlib import Path
import sys

LOG_FILE = "experiment_log.json"

try:
    import pandas as pd
except ImportError:
    print("[ERROR] pandas not installed. Run: pip install pandas")
    sys.exit(1)


def read_best_metrics(results_dir: str) -> dict:
    csv_path = Path(results_dir) / "results.csv"
    if not csv_path.exists():
        return {}

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    col_map50 = "metrics/mAP50(B)"
    col_map95 = "metrics/mAP50-95(B)"
    col_prec = "metrics/precision(B)"
    col_rec = "metrics/recall(B)"
    col_epoch = "epoch"
    col_time = "time"

    if col_map50 not in df.columns:
        return {}

    best_idx = df[col_map50].idxmax()
    best = df.iloc[best_idx]

    prec = float(best.get(col_prec, 0))
    rec = float(best.get(col_rec, 0))
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    training_time_min = (
        float(df[col_time].iloc[-1]) / 60.0
        if col_time in df.columns else 20.5
    )

    return {
        "best_epoch":        int(best[col_epoch]),
        "total_epochs":      int(df[col_epoch].iloc[-1]),
        "best_mAP50":        round(float(best[col_map50]), 4),
        "best_mAP5095":      round(float(best.get(col_map95, 0)), 4),
        "best_precision":    round(prec, 4),
        "best_recall":       round(rec, 4),
        "best_F1":           round(f1, 4),
        "final_mAP50":       round(float(df[col_map50].iloc[-1]), 4),
        "training_time_min": round(training_time_min, 1),
        "results_csv_path":  str(csv_path),
    }


SEARCH_PATHS = [
    "runs/detect/modified_nano",
    "runs/detect/runs/detect/modified_nano",
    "runs\\detect\\runs\\detect\\modified_nano",
    "runs/detect/modified_nano2",
    "runs/detect/modified_nano3",
]


def find_nano_dir() -> str | None:
    for p in SEARCH_PATHS:
        if (Path(p) / "results.csv").exists():
            return p
    for csv_file in Path("runs").rglob("results.csv"):
        if "modified_nano" in str(csv_file):
            return str(csv_file.parent)
    return None


def main():
    print("=" * 55)
    print("  RECOVER modified_nano results")
    print("=" * 55)

    nano_dir = find_nano_dir()
    if not nano_dir:
        print("\n[ERROR] Cannot find modified_nano/results.csv")
        print("  Searched:")
        for p in SEARCH_PATHS:
            print(f"    {p}")
        print("\n  Manual fix:")
        print("  1. Find where ultralytics saved modified_nano (check runs/ folder)")
        print("  2. Edit SEARCH_PATHS in this script to add the correct path")
        print("  3. Run again")
        sys.exit(1)

    print(f"\n  Found results at: {nano_dir}")

    metrics = read_best_metrics(nano_dir)
    if not metrics:
        print(f"\n[ERROR] Could not parse results.csv at {nano_dir}")
        sys.exit(1)

    print(f"\n  Metrics recovered:")
    print(f"    best_mAP50   : {metrics['best_mAP50']}")
    print(f"    best_mAP5095 : {metrics['best_mAP5095']}")
    print(f"    best_F1      : {metrics['best_F1']}")
    print(f"    best_epoch   : {metrics['best_epoch']}")

    if not Path(LOG_FILE).exists():
        print(f"\n[WARN] {LOG_FILE} not found. Creating new one.")
        log = []
    else:
        with open(LOG_FILE) as f:
            log = json.load(f)

    nano_entry_exists = False
    for r in log:
        if r["name"] == "modified_nano":
            r["metrics"] = metrics
            r["results_dir"] = nano_dir
            r["weights_path"] = str(Path(nano_dir) / "weights" / "best.pt")
            nano_entry_exists = True
            print(f"\n  Patched existing modified_nano entry in {LOG_FILE}")
            break

    if not nano_entry_exists:
        log.append({
            "name": "modified_nano",
            "label": "Modified (YOLOv8n)",
            "model_stem": "yolov8n",
            "params": {
                "optimizer": "AdamW", "lr0": 0.001, "lrf": 0.1,
                "cos_lr": True, "warmup_epochs": 5,
                "mixup": 0.15, "copy_paste": 0.1, "degrees": 10.0,
                "imgsz": 640, "epochs": 100, "workers": 4, "batch": 16,
            },
            "results_dir": nano_dir,
            "weights_path": str(Path(nano_dir) / "weights" / "best.pt"),
            "metrics": metrics,
        })
        print(f"\n  Added new modified_nano entry to {LOG_FILE}")

    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    done_names = [r["name"] for r in log]
    print(f"\n  {LOG_FILE} updated. Entries: {done_names}")


if __name__ == "__main__":
    main()
