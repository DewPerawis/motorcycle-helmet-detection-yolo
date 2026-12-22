"""
My Local GPU training (NVIDIA RTX 4060 Laptop, 8GB VRAM)

Modifications (Track B requirement):
  1. optimizer     : SGD  → AdamW   (better convergence for fine-tuning)
  2. lr0           : 0.01 → 0.001   (lower initial LR for pretrained weights)
  3. lrf           : 0.01 → 0.1     (relative final LR)
  4. cos_lr        : False → True   (cosine annealing LR schedule)
  5. warmup_epochs : 3    → 5
  6. batch         : 8    → 16      (fits 8GB VRAM)
  7. epochs        : 50   → 100
  8. mixup         : 0.0  → 0.15    (MixUp augmentation)
  9. copy_paste    : 0.0  → 0.1     (CopyPaste augmentation)
  10. degrees      : 0.0  → 10.0    (rotation augmentation)
  11. workers      : 0    → 4       (parallel data loading)
"""

import os
from ultralytics import YOLO
from multiprocessing import freeze_support

BASELINE = {
    "model": "yolov8n.pt",
    "epochs": 50,
    "batch": 8,
    "optimizer": "auto",
    "lr0": 0.01,
    "cos_lr": False,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "degrees": 0.0,
    "workers": 0,
    # Results: mAP50 ≈ 0.853, mAP50-95 ≈ 0.497 (epoch 23)
}


def main():
    if not os.path.exists("helmet_yolo_dataset/images/train"):
        print("[ERROR] helmet_yolo_dataset/ not found!")
        print("  Run: python split_dataset.py first")
        return

    print("=" * 60)
    print("  HELMET DETECTION — Modified Training (Track B)")
    print("=" * 60)
    print("\nBaseline config:", BASELINE)
    print("\nModifications applied:")
    mods = [
        ("optimizer",     "auto(SGD)", "AdamW"),
        ("lr0",           "0.01",      "0.001"),
        ("lrf",           "0.01",      "0.1"),
        ("cos_lr",        "False",     "True"),
        ("warmup_epochs", "3",         "5"),
        ("batch",         "8",         "16"),
        ("epochs",        "50",        "100"),
        ("mixup",         "0.0",       "0.15"),
        ("copy_paste",    "0.0",       "0.1"),
        ("degrees",       "0.0",       "10.0"),
        ("workers",       "0",         "4"),
    ]
    for param, before, after in mods:
        print(f"  {param:<16}: {before:<12} → {after}")
    print()

    model = YOLO("yolov8n.pt")

    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,        
        optimizer="AdamW",
        lr0=0.001,         
        lrf=0.1,          
        cos_lr=True,    
        warmup_epochs=5,
        mixup=0.15,  
        copy_paste=0.1,
        degrees=10.0,
        workers=4,  
        name="helmet_modified_local",
        project="runs/detect",
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE — Comparison Table")
    print("=" * 60)
    print(f"{'Config':<20} {'mAP50':>8} {'mAP50-95':>10}")
    print("-" * 42)
    print(f"{'Baseline':<20} {'~0.853':>8} {'~0.497':>10}")

    best_map50 = max(results.results_dict.get("metrics/mAP50(B)", 0), 0)
    best_map5095 = max(results.results_dict.get("metrics/mAP50-95(B)", 0), 0)
    print(f"{'Modified':<20} {best_map50:>8.3f} {best_map5095:>10.3f}")
    print("=" * 60)
    print(f"\nWeights saved: runs/detect/helmet_modified_local/weights/best.pt")


if __name__ == "__main__":
    freeze_support()
    main()
