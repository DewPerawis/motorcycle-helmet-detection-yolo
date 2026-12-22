import json
import csv
import time
import sys
from pathlib import Path
from datetime import datetime
from multiprocessing import freeze_support

import pandas as pd
from ultralytics import YOLO


MODIFIED_PARAMS = dict(
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.1,
    cos_lr=True,
    warmup_epochs=5,
    mixup=0.15,
    copy_paste=0.1,
    degrees=10.0,
    imgsz=640,
    epochs=100,
    workers=4,
)

EXPERIMENTS = [
    {
        "name": "baseline",
        "label": "Baseline (YOLOv8n)",
        "model_file": "yolov8n.pt",
        "skip": True,
        "results_dir": "runs/detect/helmet_detection",
        "params": dict(
            epochs=50, batch=8, imgsz=640,
            optimizer="SGD", lr0=0.01, lrf=0.01,
            cos_lr=False, warmup_epochs=3,
            mixup=0.0, copy_paste=0.0, degrees=0.0,
            workers=0,
        ),
    },
    {
        "name": "modified_nano",
        "label": "Modified (YOLOv8n)",
        "model_file": "yolov8n.pt",
        "skip": False,
        "params": {**MODIFIED_PARAMS, "batch": 16},
    },
    {
        "name": "modified_small",
        "label": "Modified (YOLOv8s)",
        "model_file": "yolov8s.pt",
        "skip": False,
        "params": {**MODIFIED_PARAMS, "batch": 16},
    },
    {
        "name": "modified_medium",
        "label": "Modified (YOLOv8m)",
        "model_file": "yolov8m.pt",
        "skip": False,
        "params": {**MODIFIED_PARAMS, "batch": 8},
    },
]

LOG_FILE = "experiment_log.json"
CSV_FILE = "experiment_results.csv"
DATA_YAML = "data.yaml"


def read_best_metrics(results_dir: str) -> dict:
    csv_path = Path(results_dir) / "results.csv"
    if not csv_path.exists():
        print(f"  [WARN] results.csv not found at {csv_path}")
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
        print(f"  [WARN] mAP50 column not found. Columns: {list(df.columns)}")
        return {}

    best_idx = df[col_map50].idxmax()
    best = df.iloc[best_idx]

    prec = float(best.get(col_prec, 0))
    rec = float(best.get(col_rec, 0))
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    training_time_min = (
        float(df[col_time].iloc[-1]) / 60.0
        if col_time in df.columns else 0.0
    )

    return {
        "best_epoch": int(best[col_epoch]),
        "total_epochs": int(df[col_epoch].iloc[-1]),
        "best_mAP50": round(float(best[col_map50]), 4),
        "best_mAP5095": round(float(best.get(col_map95, 0)), 4),
        "best_precision": round(prec, 4),
        "best_recall": round(rec, 4),
        "best_F1": round(f1, 4),
        "final_mAP50": round(float(df[col_map50].iloc[-1]), 4),
        "training_time_min": round(training_time_min, 1),
        "results_csv_path": str(csv_path),
    }


def load_log() -> list:
    if Path(LOG_FILE).exists():
        with open(LOG_FILE) as f:
            return json.load(f)
    return []


def save_log(log: list):
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    rows = []
    for r in log:
        row = {
            "name": r["name"],
            "label": r["label"],
            "model": r.get("model_stem", ""),
        }
        row.update(r.get("metrics", {}))
        p = r.get("params", {})
        row["optimizer"] = p.get("optimizer", "")
        row["lr0"] = p.get("lr0", "")
        row["batch"] = p.get("batch", "")
        row["epochs"] = p.get("epochs", "")
        row["mixup"] = p.get("mixup", "")
        rows.append(row)

    with open(CSV_FILE, "w", newline="") as f:
        if rows:
            all_keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
            writer = csv.DictWriter(f, fieldnames=all_keys, restval="",
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    print(f"  [Saved] {LOG_FILE}  |  {CSV_FILE}")


def print_table(log: list):
    header = f"\n  {'Experiment':<24} {'Model':<10} {'mAP50':>7} {'mAP50-95':>9} {'F1':>7} {'Time':>8}"
    sep = "  " + "─" * 68
    print("\n" + "=" * 70)
    print("  RESULTS SO FAR")
    print(header)
    print(sep)
    for r in log:
        m = r.get("metrics", {})
        map50 = m.get("best_mAP50", "–")
        map95 = m.get("best_mAP5095", "–")
        f1 = m.get("best_F1", "–")
        t = m.get("training_time_min", "–")
        if isinstance(map50, float): map50 = f"{map50:.4f}"
        if isinstance(map95, float): map95 = f"{map95:.4f}"
        if isinstance(f1, float): f1 = f"{f1:.4f}"
        if isinstance(t, float): t = f"{t:.1f}m"
        print(f"  {r['label']:<24} {r.get('model_stem',''):<10} "
              f"{map50:>7} {map95:>9} {f1:>7} {t:>8}")
    print("=" * 70 + "\n")


def main():
    if not Path("helmet_yolo_dataset/images/train").exists():
        print("\n[ERROR] helmet_yolo_dataset/ not found!")
        print("  Run first: python split_dataset.py\n")
        sys.exit(1)

    if not Path(DATA_YAML).exists():
        print(f"\n[ERROR] {DATA_YAML} not found!\n")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  HELMET DETECTION — Multi-Experiment Training (Track B)")
    print("  Experiments: baseline + nano + small + medium")
    print("=" * 70)

    log = load_log()
    done_names = {r["name"] for r in log}

    for exp in EXPERIMENTS:
        name = exp["name"]
        label = exp["label"]

        print(f"\n{'─' * 60}")
        print(f"  [{EXPERIMENTS.index(exp)+1}/{len(EXPERIMENTS)}]  {label}")
        print(f"{'─' * 60}")

        if name in done_names:
            print(f"  → Already done, skipping. (delete {LOG_FILE} to re-run)")
            continue

        results_dir = exp.get("results_dir", f"runs/detect/{name}")

        record = {
            "name": name,
            "label": label,
            "model_stem": Path(exp["model_file"]).stem,
            "params": exp["params"],
            "timestamp": datetime.now().isoformat(),
            "results_dir": str(results_dir),
            "weights_path": f"{results_dir}/weights/best.pt",
        }

        if exp.get("skip"):
            print("  → Loading existing results (no retrain)...")
            metrics = read_best_metrics(results_dir)
            if not metrics:
                print("  [WARN] Baseline results not found. "
                      "Run train.py first or check results_dir.")
            record["metrics"] = metrics

        else:
            print(f"  → Model  : {exp['model_file']}")
            for k, v in exp["params"].items():
                print(f"     {k:<16}: {v}")
            print()

            model = YOLO(exp["model_file"])
            t_start = time.time()

            try:
                # NOTE: do not set project="runs/detect" — some Ultralytics versions
                # create a double path (runs/detect/runs/detect/<name>).
                model.train(
                    data=DATA_YAML,
                    name=name,
                    exist_ok=True,
                    **exp["params"],
                )

            except RuntimeError as e:
                err_str = str(e).lower()
                if "out of memory" in err_str:
                    new_batch = max(exp["params"].get("batch", 8) // 2, 2)
                    print(f"\n  [OOM] CUDA out of memory! Retrying with batch={new_batch}…")
                    exp["params"]["batch"] = new_batch
                    record["params"]["batch"] = new_batch
                    record["oom_fallback"] = True
                    model = YOLO(exp["model_file"])
                    model.train(
                        data=DATA_YAML,
                        name=name,
                        exist_ok=True,
                        **exp["params"],
                    )
                else:
                    record["error"] = str(e)
                    log.append(record)
                    save_log(log)
                    raise

            elapsed_min = (time.time() - t_start) / 60.0
            print(f"\n  Training finished in {elapsed_min:.1f} min")

            actual_save_dir = str(model.trainer.save_dir)
            print(f"  Actual save dir: {actual_save_dir}")
            results_dir = actual_save_dir

            record["results_dir"] = actual_save_dir
            record["weights_path"] = str(Path(actual_save_dir) / "weights" / "best.pt")

            metrics = read_best_metrics(results_dir)
            metrics["actual_training_time_min"] = round(elapsed_min, 1)
            record["metrics"] = metrics

        log.append(record)
        save_log(log)
        print_table(log)

    print("\nAll experiments complete!")
    print(f"   Results → {LOG_FILE}  |  {CSV_FILE}\n")


if __name__ == "__main__":
    freeze_support()
    main()
