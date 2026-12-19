"""Verify the bundle in place or restore it to a new directory. Python 3.9+."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", nargs="?", type=Path, help="New directory to create")
parser.add_argument("--skip-public", action="store_true", help="Skip archives 08 and 09")
parser.add_argument("--weights", type=Path, default=REPO.parent / "Drive_Weight")
args = parser.parse_args()
dest = args.destination
if dest:
    dest.mkdir(parents=True, exist_ok=False)

def check(stream, spec, name, copy=False):
    h = hashlib.sha256()
    n = 0
    target = (dest / name).resolve() if dest and copy else None
    if target:
        if not target.is_relative_to(dest.resolve()):
            raise ValueError(name)
        target.parent.mkdir(parents=True, exist_ok=True)
    writer = target.open("xb") if target else None
    try:
        while block := stream.read(4 * 1024 * 1024):
            n += len(block)
            h.update(block)
            if writer:
                writer.write(block)
        if n != spec["bytes"] or h.hexdigest() != spec["sha256"]:
            raise ValueError("Size or SHA-256 mismatch for " + name)
    finally:
        if writer:
            writer.close()

count = 0
for name, spec in json.loads((REPO / "inference_steps" / "weights.json").read_text("utf8")).items():
    if args.skip_public and "_public_" in name:
        continue
    if Path(name).name != name:
        raise ValueError(name)
    path = args.weights / name
    with path.open("rb") as f:
        check(f, spec, name, "members" not in spec)
    if "members" in spec:
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) != sorted(spec["members"]):
                raise ValueError("Unexpected file list in " + name)
            for key, obj in spec["members"].items():
                with z.open(key) as f:
                    check(f, obj, key, True)
                    count += 1
    else:
        count += 1
    print("OK", name, flush=True)
print("Verified", count, "files.", "Restored to " + str(dest) if dest else "")
