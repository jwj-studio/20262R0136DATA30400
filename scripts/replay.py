"""Replay the final ranking with the saved classifier and rankers."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--download", action="store_true", help="Fetch missing replay weights")
parser.add_argument("--weights", type=Path, default=REPO.parent / "Drive_Weight")
parser.add_argument("--output", type=Path, default=REPO / "outputs/verified_joint.csv")
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output CSV path")
sys.path.insert(0, str(REPO))
root = args.weights
if args.download:
    from scripts.download_weights import download
    download(root, minimal=True)
manifest = json.loads((REPO / "inference_steps/weights.json").read_text("utf8"))
for name in ("07_fusion.zip", "10_matcher.npz"):
    with (root / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[name]["sha256"]:
            parser.error(f"SHA-256 mismatch for {name}")

import main
import lightgbm
import numpy as np
from scipy.special import expit
from src import joint, ranking

with np.load(root / "10_matcher.npz", allow_pickle=False) as f:
    params = dict(f)

class Matcher:
    def predict_proba(self, x):
        h = x.copy()
        h -= params["mean"]
        h /= params["scale"]
        for i in range(3):
            h = h @ params[f"W{i}"]
            h += params[f"b{i}"]
            if i < 2:
                np.maximum(h, 0, out=h)
        p = expit(h.ravel())
        return np.column_stack([1 - p, p])

def load_rankers():
    prefix = "outputs/39_joint_aspect/expand72/search78/extra/"
    with zipfile.ZipFile(root / "07_fusion.zip") as z:
        linear = np.load(io.BytesIO(z.read(prefix + "linear83.npy")))
        tree = z.read(prefix + "tree83.txt").decode("utf8")
    return linear, lightgbm.Booster(model_str=tree)

# Override only this process. Keep the submission's input and output checks.
joint.train_matcher = lambda _: Matcher()
ranking.load_rankers = load_rankers
sys.argv = ["main.py", "--output", str(args.output.resolve())]
main.main()
