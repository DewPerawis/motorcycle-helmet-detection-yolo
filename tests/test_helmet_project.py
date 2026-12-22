import copy
import csv
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import verify_results
from convert_voc_to_yolo import convert_annotation, voc_box_to_yolo
from split_dataset import split_file_list

# Built from parts so that this file does not contain the strings itself.
FORBIDDEN = ["66" + "88", "@" + "student", "SN23341" + "J001185", "Mst" + "xa",
             "drive.google" + ".com", "C:\\" + "Users"]
TEXT_TYPES = {".py", ".md", ".txt", ".json", ".csv", ".yaml", ".yml"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "runs", "dataset", "helmet_yolo_dataset"}

XML = """<annotation><size><width>400</width><height>200</height></size>
<object><name>With Helmet</name><bndbox><xmin>100</xmin><ymin>50</ymin>
<xmax>200</xmax><ymax>150</ymax></bndbox></object>
<object><name>Bicycle</name><bndbox><xmin>1</xmin><ymin>1</ymin>
<xmax>2</xmax><ymax>2</ymax></bndbox></object>
<object><name>Without Helmet</name><bndbox><xmin>0</xmin><ymin>0</ymin>
<xmax>400</xmax><ymax>200</ymax></bndbox></object></annotation>"""


def project_files():
    return [p for p in ROOT.rglob("*")
            if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts)]


class VerifyResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = json.loads((ROOT / "experiment_log.json").read_text(encoding="utf-8"))
        with open(ROOT / "experiment_results.csv", encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_script_passes(self):
        done = subprocess.run([sys.executable, str(ROOT / "scripts/verify_results.py")],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_changed_metric_is_reported(self):
        log = copy.deepcopy(self.log)
        log[3]["metrics"]["final_mAP50"] += 0.01
        self.assertEqual(len(verify_results.compare_logs(log, self.rows)), 1)

    def test_a_changed_ranking_is_reported(self):
        log = copy.deepcopy(self.log)
        log[4]["metrics"]["best_mAP50"] = 0.9
        self.assertEqual(len(verify_results.check_ranking(log)), 2)

    def test_local_paths_are_detected(self):
        self.assertTrue(verify_results.has_local_path("D:\\work\\runs"))
        self.assertFalse(verify_results.has_local_path("runs/detect/baseline"))


class ConversionTests(unittest.TestCase):
    def test_box_math(self):
        self.assertEqual(voc_box_to_yolo(100, 50, 200, 150, 400, 200), (0.375, 0.5, 0.25, 0.5))

    def test_annotation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.xml"
            path.write_text(XML, encoding="utf-8")
            lines = convert_annotation(path)
        self.assertEqual(lines, ["0 0.375 0.5 0.25 0.5", "1 0.5 0.5 1.0 1.0"])
        for line in lines:
            self.assertTrue(all(0 <= float(value) <= 1 for value in line.split()[1:]))


class SplitTests(unittest.TestCase):
    FILES = [f"BikesHelmets{i}.png" for i in range(764)]

    def test_split_is_80_20_without_overlap(self):
        train, val = split_file_list(self.FILES)
        self.assertEqual((len(train), len(val)), (611, 153))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(self.FILES))

    def test_split_is_repeatable_in_any_input_order(self):
        self.assertEqual(split_file_list(self.FILES), split_file_list(self.FILES[::-1]))

    def test_seed_changes_the_split(self):
        self.assertNotEqual(split_file_list(self.FILES)[1], split_file_list(self.FILES, seed=1)[1])


class DemoTests(unittest.TestCase):
    def run_demo(self, *args, **env):
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run([sys.executable, str(ROOT / "demo.py"), *args], cwd=folder,
                                  env={**os.environ, "MODEL_PATH": "", **env},
                                  capture_output=True, text=True)

    def test_missing_weights_are_explained(self):
        for done, message in [
            (self.run_demo(), "No trained weights found"),
            (self.run_demo("--model", "a.pt"), "Model weights not found: a.pt"),
            (self.run_demo(MODEL_PATH="b.pt"), "Model weights not found: b.pt"),
        ]:
            with self.subTest(message=message):
                self.assertEqual(done.returncode, 1)
                self.assertIn(message, done.stderr)


class RepositoryTests(unittest.TestCase):
    def test_python_files_compile(self):
        files = [p for p in project_files() if p.suffix == ".py"]
        self.assertGreaterEqual(len(files), 14)
        with tempfile.TemporaryDirectory() as folder:
            for path in files:
                with self.subTest(file=path.name):
                    py_compile.compile(str(path), cfile=str(Path(folder) / "out.pyc"), doraise=True)

    def test_no_personal_data(self):
        for path in project_files():
            if path.suffix in TEXT_TYPES or path.name == ".gitignore":
                text = path.read_text(encoding="utf-8").lower()
                for value in FORBIDDEN:
                    with self.subTest(file=str(path.relative_to(ROOT))):
                        self.assertFalse(value.lower() in text, "personal data found")

    def test_readme_matches_the_results(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("80/20", readme)
        with open(ROOT / "experiment_results.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                line = next(x for x in readme.splitlines() if f"`{row['name']}`" in x and x.startswith("|"))
                for metric in verify_results.METRICS[1:]:
                    self.assertIn(f"{float(row[metric]):.4f}", line)

    def test_readme_images_exist(self):
        images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(len(images), 4)
        for image in images:
            self.assertTrue((ROOT / image).is_file(), image)


if __name__ == "__main__":
    unittest.main()
