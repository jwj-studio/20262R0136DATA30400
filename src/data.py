"""Read intermediate model outputs and write a validated contest CSV."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXPECTED = {
    "joint": "33b7418bbfea2be5804e1cadfd6df41c925bb790ddc58d65e1b38c27bbe7dc34",
    "full": "ed5cc99e0b64f1bd1bd252e10265f6c5f357c93b685ae3f8f87ffa2362de43cf",
    "83A": "df687978733d062f04231299025a2ca3455d356086ddffc15b39feb54053c55d",
}


def verify_inputs():
    files = json.loads((ARTIFACTS / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in files.items():
        if hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artifact checksum mismatch for {name}")


def load(name):
    with np.load(ARTIFACTS / f"{name}.npz", allow_pickle=False) as archive:
        return dict(archive)


def select(candidates, scores):
    if candidates.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid candidate scores")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(candidates, order, axis=1)


def write_csv(path, data, predictions):
    queries, ids = data["queries"], data["catalog"]
    if predictions.shape != (19858, 10) or len(set(queries)) != 19858 or len(queries) != 19858:
        raise ValueError("Unexpected submission dimensions or repeated query IDs")
    if predictions.min() < 0 or predictions.max() >= len(ids) or len(set(ids)) != 50000:
        raise ValueError("Invalid product ID")
    if (np.diff(np.sort(predictions, axis=1), axis=1) == 0).any():
        raise ValueError("A row contains duplicate products")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        writer.writerows([key, *row] for key, row in zip(queries, ids[predictions]))
    return hashlib.sha256(path.read_bytes()).hexdigest()
