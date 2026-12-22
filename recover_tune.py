"""
recover_tune.py
===============
Run once to recover best_hyperparams.json when tune_best_model.py finished
tuning but failed to read the YAML file (encoding error).

Finds the best_hyperparameters.yaml saved by Ultralytics and writes it as
best_hyperparams.json, so tuning does not have to be repeated.

Usage:
  python recover_tune.py
  python tune_best_model.py  (skips phase 1, runs phase 2, about 45 min)
"""

import json
import sys
from pathlib import Path

BEST_PARAMS_FILE = "best_hyperparams.json"


def find_tune_yaml() -> Path | None:
    """Return the newest best_hyperparameters.yaml saved by Ultralytics."""
    candidates = []

    for p in Path("runs").rglob("best_hyperparameters.yaml"):
        candidates.append(p)

    if not candidates:
        return None

    return max(candidates, key=lambda p: p.stat().st_mtime)


def main():
    print("=" * 55)
    print("  RECOVER tuning results → best_hyperparams.json")
    print("=" * 55)

    yaml_path = find_tune_yaml()

    if not yaml_path:
        print("\n[ERROR] best_hyperparameters.yaml not found")
        print("  Look for it in the runs/ folder,")
        print("  or delete best_hyperparams.json and run tune_best_model.py again.")
        sys.exit(1)

    print(f"\n  Found: {yaml_path}")

    # load with explicit utf-8 encoding (fix for Windows cp874 issue)
    try:
        import yaml
        with open(yaml_path, encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[ERROR] Cannot read the file: {e}")
        sys.exit(1)

    if not params:
        print("[ERROR] The YAML file is empty")
        sys.exit(1)

    print(f"\n  Best hyperparameters found ({len(params)} params):")
    for k, v in sorted(params.items()):
        print(f"    {k:<22}: {v}")

    with open(BEST_PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"\n  [Saved] {BEST_PARAMS_FILE}")


if __name__ == "__main__":
    main()
