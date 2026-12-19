"""CPU checks for the isolated GPU launcher."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import inference
from src import joint


class InferenceTests(unittest.TestCase):
    def test_frozen_matcher(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matcher.npz"
            np.savez(path, mean=np.ones(2), scale=np.full(2, 2.),
                     W0=np.eye(2), W1=np.eye(2), W2=np.array([[1.], [-1.]]),
                     b0=np.zeros(2), b1=np.zeros(2), b2=np.zeros(1))
            x = np.array([[3., 1.], [0., 0.]])
            p = inference.Matcher(path).predict_proba(x)
            np.testing.assert_allclose(p[:, 1], [1 / (1 + np.exp(-1)), .5])
            np.testing.assert_allclose(p.sum(1), 1)

    def test_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            steps = work / "steps"
            train = work / "training"
            steps.mkdir()
            train.mkdir()
            for f in inference.STEPS.glob("*.py"):
                (steps / f.name).write_bytes(f.read_bytes())
            for f in ("weights.json",):
                (steps / f).write_text("{}")
            (train / "inputs.json").write_text("{}")
            for f in ("layout.json", "utils.py"):
                (train / f).write_bytes((inference.TRAINING / f).read_bytes())
            import shutil
            shutil.copytree(inference.TRAINING / "stages", train / "stages")
            with patch.object(inference, "TRAINING", train), patch.object(inference, "STEPS", steps):
                inference.stage_files(work, work, work)
            for script in (work / "outputs").rglob("*.py"):
                compile(script.read_bytes(), str(script), "exec")
            self.assertFalse((work / "artifacts").exists())
            self.assertTrue((work / "outputs/final89/score89.py").is_file())

    def test_checkpoint_manifest(self):
        public = json.loads((inference.TRAINING / "inputs.json").read_text())
        payload = json.loads((inference.STEPS / "weights.json").read_text())
        members = {k: v["sha256"] for z in payload.values() for k,v in z.get("members", {}).items()}
        for name, sha in public.items():
            if name.startswith("outputs/"):
                self.assertEqual(sha, members[name])
        self.assertIn("10_matcher.npz", payload)
        self.assertEqual(len(members), 71)
