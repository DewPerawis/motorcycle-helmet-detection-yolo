"""
Hyperparameter Tuning for YOLOv8m (best model from the experiment comparison)

Output:
  runs/detect/tune/          ← tuning trials
  best_hyperparams.json      ← best hyperparameters found
  runs/detect/tuned_medium/  ← final trained model
  experiment_log.json        ← updated with tuned results
"""

import json
import time
import csv
import sys
from pathlib import Path
from datetime import datetime
from multiprocessing import freeze_support

import pandas as pd
from ultralytics import YOLO

MODEL_FILE = "yolov8m.pt"
DATA_YAML = "data.yaml"
LOG_FILE = "experiment_log.json"
BEST_PARAMS_FILE = "best_hyperparams.json"

TUNE_ITERATIONS = 25
TUNE_EPOCHS = 15
FINAL_EPOCHS = 100
FINAL_NAME = "tuned_medium"

WARM_START = {
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.1,
    "cos_lr": True,
    "warmup_epochs": 5,
    "batch": 8,
    "mixup": 0.15,
    "copy_paste": 0.1,
    "degrees": 10.0,
    "imgsz": 640,
    "workers": 4,
}


def load_log() -> list:
    if Path(LOG_FILE).exists():
        with open(LOG_FILE) as f:
            return json.load(f)
    return []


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

    if col_map50 not in df.columns:
        return {}

    best_idx = df[col_map50].idxmax()
    best = df.iloc[best_idx]
    prec = float(best.get(col_prec, 0))
    rec = float(best.get(col_rec, 0))
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    t = float(df["time"].iloc[-1]) / 60.0 if "time" in df.columns else 0

    return {
        "best_epoch": int(best["epoch"]),
        "total_epochs": int(df["epoch"].iloc[-1]),
        "best_mAP50": round(float(best[col_map50]), 4),
        "best_mAP5095": round(float(best.get(col_map95, 0)), 4),
        "best_precision": round(prec, 4),
        "best_recall": round(rec, 4),
        "best_F1": round(f1, 4),
        "final_mAP50": round(float(df[col_map50].iloc[-1]), 4),
        "training_time_min": round(t, 1),
        "results_csv_path": str(csv_path),
    }


def save_log(log: list):
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    rows = []
    for r in log:
        row = {"name": r["name"], "label": r["label"],
               "model": r.get("model_stem", "")}
        row.update(r.get("metrics", {}))
        p = r.get("params", {})
        for k in ("optimizer", "lr0", "batch", "epochs", "mixup"):
            row[k] = p.get(k, "")
        rows.append(row)

    if rows:
        all_keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
        with open("experiment_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys,
                                    restval="", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def estimate_time(iterations: int, epochs: int) -> str:
    secs = iterations * epochs * 30
    h = secs // 3600
    m = (secs % 3600) // 60
    return f"~{h}h {m}m"


def run_tuning() -> dict:
    print("\n" + "=" * 65)
    print("  PHASE 1 — Hyperparameter Tuning (Ultralytics tune())")
    print("=" * 65)
    print(f"\n  Model      : {MODEL_FILE}")
    print(f"  Iterations : {TUNE_ITERATIONS} trials")
    print(f"  Epochs     : {TUNE_EPOCHS} per trial")
    print(f"  Estimated  : {estimate_time(TUNE_ITERATIONS, TUNE_EPOCHS)}")
    print(f"\n  Search space covers:")
    print("    • Learning rate (lr0, lrf)")
    print("    • Augmentation (degrees, mixup, copy_paste, mosaic, hsv_*)")
    print("    • Loss weights (box, cls, dfl)")
    print("    • Warmup params (warmup_epochs, warmup_momentum)")
    print()

    model = YOLO(MODEL_FILE)
    t_start = time.time()

    result = model.tune(
        data=DATA_YAML,
        epochs=TUNE_EPOCHS,
        iterations=TUNE_ITERATIONS,
        optimizer=WARM_START["optimizer"],
        imgsz=WARM_START["imgsz"],
        batch=WARM_START["batch"],
        workers=WARM_START["workers"],
        cos_lr=WARM_START["cos_lr"],
        plots=True,
        save=True,
        val=True,
    )

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n  Tuning finished in {elapsed:.1f} min")

    best_params = {}

    if isinstance(result, dict):
        best_params = result
    else:
        try:
            best_params = vars(result)
        except Exception:
            pass

    if not best_params:
        import yaml
        yaml_candidates = list(Path("runs").rglob("best_hyperparameters.yaml"))
        if yaml_candidates:
            yaml_path = max(yaml_candidates, key=lambda p: p.stat().st_mtime)
            with open(yaml_path, encoding="utf-8") as f:
                best_params = yaml.safe_load(f) or {}
            print(f"  Loaded best params from: {yaml_path}")

    if not best_params:
        print("  [WARN] Could not extract best params. Using warm-start config.")
        best_params = WARM_START.copy()

    best_params["optimizer"] = WARM_START["optimizer"]
    best_params["batch"] = WARM_START["batch"]
    best_params["imgsz"] = WARM_START["imgsz"]
    best_params["workers"] = WARM_START["workers"]
    best_params["cos_lr"] = WARM_START["cos_lr"]

    print(f"\n  Best hyperparameters found:")
    for k, v in sorted(best_params.items()):
        print(f"    {k:<20}: {v}")

    with open(BEST_PARAMS_FILE, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\n  [Saved] {BEST_PARAMS_FILE}")

    return best_params


def run_final_training(best_params: dict):
    print("\n" + "=" * 65)
    print("  PHASE 2 — Final Training with Best Hyperparameters")
    print("=" * 65)
    print(f"\n  Model      : {MODEL_FILE}")
    print(f"  Epochs     : {FINAL_EPOCHS}")
    print(f"  Name       : {FINAL_NAME}")
    print(f"  Estimated  : {estimate_time(1, FINAL_EPOCHS)}")
    print()

    TRAIN_SKIP_KEYS = {"task", "mode", "source", "vid_stride", "stream_buffer",
                       "visualize", "augment", "agnostic_nms", "classes",
                       "retina_masks", "embed", "show", "save_frames",
                       "save_txt", "save_conf", "save_crop", "show_labels",
                       "show_conf", "show_boxes", "line_width", "format",
                       "keras", "optimize", "int8", "dynamic", "simplify",
                       "opset", "workspace", "nms", "cfg", "tracker"}

    train_params = {
        k: v for k, v in best_params.items()
        if k not in TRAIN_SKIP_KEYS
        and not k.startswith("_")
        and v is not None
    }

    train_params["epochs"] = FINAL_EPOCHS
    train_params.setdefault("batch", WARM_START["batch"])
    train_params.setdefault("imgsz", WARM_START["imgsz"])
    train_params.setdefault("optimizer", WARM_START["optimizer"])
    train_params.setdefault("workers", WARM_START["workers"])

    print("  Training params:")
    for k, v in sorted(train_params.items()):
        orig = WARM_START.get(k)
        changed = " ← TUNED" if orig is not None and v != orig else ""
        print(f"    {k:<20}: {v}{changed}")
    print()

    model = YOLO(MODEL_FILE)
    t_start = time.time()

    try:
        model.train(
            data=DATA_YAML,
            name=FINAL_NAME,
            exist_ok=True,
            **train_params,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n  [OOM] Reducing batch size to 4 and retrying...")
            train_params["batch"] = 4
            model = YOLO(MODEL_FILE)
            model.train(
                data=DATA_YAML,
                name=FINAL_NAME,
                exist_ok=True,
                **train_params,
            )
        else:
            raise

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"\n  Final training finished in {elapsed_min:.1f} min")

    actual_save_dir = str(model.trainer.save_dir)
    print(f"  Saved to: {actual_save_dir}")

    metrics = read_best_metrics(actual_save_dir)
    metrics["actual_training_time_min"] = round(elapsed_min, 1)

    log = load_log()
    done_names = {r["name"] for r in log}

    record = {
        "name": "tuned_medium",
        "label": "Tuned (YOLOv8m)",
        "model_stem": "yolov8m",
        "params": train_params,
        "results_dir": actual_save_dir,
        "weights_path": str(Path(actual_save_dir) / "weights" / "best.pt"),
        "timestamp": datetime.now().isoformat(),
        "tuning_params_file": BEST_PARAMS_FILE,
        "metrics": metrics,
    }

    if "tuned_medium" in done_names:
        for i, r in enumerate(log):
            if r["name"] == "tuned_medium":
                log[i] = record
                break
    else:
        log.append(record)

    save_log(log)
    print(f"  [Saved] experiment_log.json updated")

    return metrics


def print_final_comparison(metrics: dict):
    print("\n" + "=" * 65)
    print("  FINAL COMPARISON")
    print("=" * 65)

    log = load_log()
    print(f"\n  {'Experiment':<24} {'mAP50':>7} {'mAP50-95':>9} {'F1':>7}")
    print("  " + "─" * 52)

    for r in log:
        m = r.get("metrics", {})
        if not m:
            continue
        map50 = m.get("best_mAP50", 0)
        map95 = m.get("best_mAP5095", 0)
        f1 = m.get("best_F1", 0)
        marker = " ⭐" if r["name"] == "tuned_medium" else ""
        print(f"  {r['label']:<24} {map50:>7.4f} {map95:>9.4f} {f1:>7.4f}{marker}")

    print("\n  Tuning complete!\n")


def main():
    if not Path("helmet_yolo_dataset/images/train").exists():
        print("[ERROR] helmet_yolo_dataset/ not found.")
        print("  Run: python split_dataset.py  first")
        sys.exit(1)

    if not Path(DATA_YAML).exists():
        print(f"[ERROR] {DATA_YAML} not found.")
        sys.exit(1)

    print("\n" + "=" * 65)
    print("  YOLOv8m Hyperparameter Tuning — ITCS351 Track B")
    print("=" * 65)
    print(f"\n  Total estimated time: {estimate_time(TUNE_ITERATIONS, TUNE_EPOCHS)}"
          f" tuning + ~45 min final train")
    print(f"  Tuning: {TUNE_ITERATIONS} iterations × {TUNE_EPOCHS} epochs")
    print(f"  Final : {FINAL_EPOCHS} epochs with best found params")

    total_start = time.time()

    if Path(BEST_PARAMS_FILE).exists():
        print(f"\n  [SKIP] {BEST_PARAMS_FILE} already exists.")
        print("  → Loading existing best hyperparameters...")
        with open(BEST_PARAMS_FILE) as f:
            best_params = json.load(f)
        print(f"  → To re-tune: delete {BEST_PARAMS_FILE} and re-run")
    else:
        best_params = run_tuning()

    metrics = run_final_training(best_params)

    total_elapsed = (time.time() - total_start) / 60.0
    print(f"\n  Total wall time: {total_elapsed:.1f} min")

    print_final_comparison(metrics)


if __name__ == "__main__":
    freeze_support()
    main()
