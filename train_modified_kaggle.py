"""
train_modified_kaggle.py
========================
Kaggle training (T4 GPU, 16GB VRAM)
Course : ITCS351 Introduction to Computer Vision
Track  : B — Model Fine-tuning or Modification

Modifications from baseline (YOLOv8n → YOLOv8s):
  1. model         : yolov8n   → yolov8s    (larger model)
  2. optimizer     : SGD       → AdamW
  3. lr0           : 0.01      → 0.001
  4. lrf           : 0.01      → 0.1
  5. cos_lr        : False     → True
  6. warmup_epochs : 3         → 5
  7. batch         : 8         → 32          (T4 16GB)
  8. epochs        : 50        → 100
  9. mixup         : 0.0       → 0.15
  10. copy_paste   : 0.0       → 0.1
  11. degrees      : 0.0       → 10.0
  12. workers      : 0         → 2           (Kaggle CPU limit)

HOW TO RUN ON KAGGLE:
  1. Create new Kaggle notebook
  2. Enable GPU: Settings → Accelerator → GPU T4 x1
  3. Upload this file + data.yaml + helmet_yolo_dataset/ to Kaggle Dataset
  4. First cell:  !pip install ultralytics -q
  5. Next cell:   !python train_modified_kaggle.py
  6. Download: runs/detect/helmet_modified_kaggle/weights/best.pt
"""

import os
from ultralytics import YOLO

IS_KAGGLE = os.path.exists("/kaggle/working")
WORKING_DIR = "/kaggle/working" if IS_KAGGLE else "."
DATA_YAML = os.path.join(WORKING_DIR, "data.yaml")

print(f"Running in: {'Kaggle' if IS_KAGGLE else 'Local'}")
print(f"Data YAML : {DATA_YAML}")

if not os.path.exists(os.path.join(WORKING_DIR, "helmet_yolo_dataset/images/train")):
    print("[ERROR] helmet_yolo_dataset/ not found!")
    print("  → On Kaggle: upload the dataset folder to /kaggle/working/")
    print("  → Locally: run python split_dataset.py first")
    exit(1)

if IS_KAGGLE:
    import yaml
    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)
    cfg["train"] = "/kaggle/working/helmet_yolo_dataset/images/train"
    cfg["val"] = "/kaggle/working/helmet_yolo_dataset/images/val"
    with open(DATA_YAML, "w") as f:
        yaml.dump(cfg, f)
    print("[INFO] data.yaml paths updated for Kaggle")

print("\n" + "=" * 60)
print("  HELMET DETECTION — Kaggle Training (Track B)")
print("=" * 60)
mods = [
    ("model",         "yolov8n",   "yolov8s"),
    ("optimizer",     "auto(SGD)", "AdamW"),
    ("lr0",           "0.01",      "0.001"),
    ("lrf",           "0.01",      "0.1"),
    ("cos_lr",        "False",     "True"),
    ("warmup_epochs", "3",         "5"),
    ("batch",         "8",         "32"),
    ("epochs",        "50",        "100"),
    ("mixup",         "0.0",       "0.15"),
    ("copy_paste",    "0.0",       "0.1"),
    ("degrees",       "0.0",       "10.0"),
]
print(f"\n  {'Parameter':<16} {'Baseline':>12}  →  {'Modified':>12}")
print("  " + "-" * 46)
for param, before, after in mods:
    print(f"  {param:<16} {before:>12}  →  {after:>12}")
print()

model = YOLO("yolov8s.pt")

results = model.train(
    data=DATA_YAML,
    epochs=100,
    imgsz=640,
    batch=32,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.1,
    cos_lr=True,
    warmup_epochs=5,
    mixup=0.15,
    copy_paste=0.1,
    degrees=10.0,
    workers=2,
    name="helmet_modified_kaggle",
    project=os.path.join(WORKING_DIR, "runs/detect"),
    exist_ok=True,
)

print("\n" + "=" * 60)
print("  TRAINING COMPLETE — Comparison Table")
print("=" * 60)
print(f"{'Config':<22} {'Model':>8} {'mAP50':>8} {'mAP50-95':>10}")
print("-" * 52)
print(f"{'Baseline':<22} {'YOLOv8n':>8} {'~0.853':>8} {'~0.497':>10}")

best_map50 = results.results_dict.get("metrics/mAP50(B)", 0)
best_map5095 = results.results_dict.get("metrics/mAP50-95(B)", 0)
print(f"{'Modified (Kaggle)':<22} {'YOLOv8s':>8} {best_map50:>8.3f} {best_map5095:>10.3f}")
print("=" * 60)

save_path = os.path.join(WORKING_DIR, "runs/detect/helmet_modified_kaggle/weights/best.pt")
print(f"\nWeights saved: {save_path}")
