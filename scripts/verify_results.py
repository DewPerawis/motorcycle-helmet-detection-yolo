"""Check that the saved experiment results agree with each other.

Uses only the Python standard library:  python scripts/verify_results.py
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ["baseline", "modified_nano", "modified_small", "modified_medium", "tuned_medium"]
METRICS = ["best_epoch", "best_mAP50", "best_mAP5095", "best_precision",
           "best_recall", "best_F1", "final_mAP50"]
CHARTS = ["01_comparison_table.png", "02_map_barchart.png",
          "03_learning_curves.png", "04_precision_recall_f1.png"]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TOLERANCE = 1e-4


def compare_logs(log, rows):
    """Return the differences between the JSON log and the CSV rows."""
    problems = []
    if [r["name"] for r in log] != EXPERIMENTS:
        problems.append("experiment_log.json does not list the 5 expected experiments")
    if [r["name"] for r in rows] != [r["name"] for r in log]:
        problems.append("the CSV and JSON files list different experiments")
    for entry, row in zip(log, rows):
        for metric in METRICS:
            if abs(entry["metrics"][metric] - float(row[metric])) > TOLERANCE:
                problems.append(f"{entry['name']}: {metric} differs between JSON and CSV")
        precision, recall = entry["metrics"]["best_precision"], entry["metrics"]["best_recall"]
        f1 = 2 * precision * recall / (precision + recall)
        if abs(f1 - entry["metrics"]["best_F1"]) > TOLERANCE:
            problems.append(f"{entry['name']}: F1 does not match precision and recall")
    return problems


def check_ranking(log):
    """The best model must be modified_medium, with tuned_medium below it."""
    scores = {r["name"]: r["metrics"]["best_mAP50"] for r in log}
    problems = []
    if max(scores, key=scores.get) != "modified_medium" or scores["modified_medium"] != 0.8667:
        problems.append("modified_medium is not the best model at 0.8667")
    if scores.get("tuned_medium") != 0.8414:
        problems.append("tuned_medium is not recorded at 0.8414")
    return problems


def check_tuned_parameters(log, best):
    """Every tuned value must have been used in the final training run."""
    params = next(r["params"] for r in log if r["name"] == "tuned_medium")
    return [f"tuned_medium: {key} differs from best_hyperparams.json"
            for key, value in best.items() if params.get(key) != value]


def has_local_path(text):
    return bool(re.search(r"[A-Za-z]:\\|\\\\|/(home|Users)/", text))


def verify():
    """Return (experiment log, list of problems)."""
    log_text = (ROOT / "experiment_log.json").read_text(encoding="utf-8")
    csv_text = (ROOT / "experiment_results.csv").read_text(encoding="utf-8")
    log = json.loads(log_text)
    rows = list(csv.DictReader(csv_text.splitlines()))
    best = json.loads((ROOT / "best_hyperparams.json").read_text(encoding="utf-8"))
    data = (ROOT / "data.yaml").read_text(encoding="utf-8")

    problems = compare_logs(log, rows) + check_ranking(log) + check_tuned_parameters(log, best)
    if "nc: 2" not in data or "names: ['helmet', 'head']" not in data:
        problems.append("data.yaml does not define the classes helmet and head")
    for name, text in [("experiment_log.json", log_text), ("experiment_results.csv", csv_text)]:
        if has_local_path(text):
            problems.append(f"{name} contains a local path")
    for chart in CHARTS:
        path = ROOT / "report" / chart
        if not path.is_file() or path.read_bytes()[:8] != PNG_SIGNATURE:
            problems.append(f"missing or invalid PNG: report/{chart}")
    return log, problems


def main():
    log, problems = verify()
    print(f"{'Experiment':<17} {'Epoch':>5} {'mAP@0.5':>8} {'mAP@0.5:0.95':>13} {'F1':>7}")
    for entry in log:
        m = entry["metrics"]
        print(f"{entry['name']:<17} {m['best_epoch']:>5} {m['best_mAP50']:>8.4f} "
              f"{m['best_mAP5095']:>13.4f} {m['best_F1']:>7.4f}")
    for problem in problems:
        print("FAIL:", problem)
    print("All checks passed." if not problems else f"{len(problems)} check(s) failed.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
