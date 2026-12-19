"""Check source staging without importing torch or launching a training job."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class TrainingLayoutTests(unittest.TestCase):
    def test_inspection_and_staging(self):
        original = Path(__file__).resolve().parents[1] / "training"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "training"
            shutil.copytree(original, root, ignore=shutil.ignore_patterns(
                "outputs", "data", "regenerated", "__pycache__"))

            def run(*args, check=True):
                return subprocess.run(
                    [sys.executable, str(root / "rebuild.py"), *args],
                    check=check, capture_output=True, text=True, cwd=work,
                )

            plan = run("--list").stdout
            self.assertIn("102 top-level jobs", plan)
            self.assertFalse((root / "outputs").exists())
            run("--prepare")
            scripts = sorted((root / "outputs").rglob("*.py"))
            self.assertEqual(len(scripts), 101)
            run("--prepare")
            scripts[0].write_text("# local change", encoding="utf-8")
            self.assertNotEqual(run("--prepare", check=False).returncode, 0)
            self.assertEqual(scripts[0].read_text(encoding="utf-8"), "# local change")
