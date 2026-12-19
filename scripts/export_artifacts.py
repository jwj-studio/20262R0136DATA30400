"""Export only numeric search inputs. Never store target predictions or raw review text."""
from pathlib import Path
import argparse
import json
import hashlib
import shutil
import numpy as np

def load_release(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
    def describe(rows):
        return np.array([[[r["timestamp"], r["rating"], float(r["verified_purchase"]),
                           r["helpful_vote"], len(r["text"])] for r in row["reviews"]]
                         for row in rows], dtype=np.float64)
    catalog = [x["item_id"] for x in read("catalog")]
    train, test = read("train_gold"), read("test_queries")
    indices = {v: i for i, v in enumerate(catalog)}
    return dict(catalog=np.array(catalog), queries=np.array([x["query_id"] for x in test]),
                train=describe(train), test=describe(test),
                gold=np.array([indices[x["item_id"]] for x in train]))

def export(root, out):
    stages = root / "outputs"
    joint = stages / "39_joint_aspect"
    search = joint / "expand72" / "search78"
    full = stages / "final89"
    out.mkdir(parents=True, exist_ok=True)
    release = load_release(root / "data" / "project_release")
    split = np.load(joint / "warm67" / "split67.npz")
    np.testing.assert_array_equal(release["gold"], split["gold"])
    np.savez_compressed(out / "metadata.npz", **release, order=split["o"].astype("uint8"),
                        arm=split["arm"], val=split["va"])
    for tag in ("test", "proxy0", "proxy1", "val"):
        pool = np.load(search / (tag + "short.npz"))
        prior = np.load(search / (tag + "prior.npz"))["features"]
        # These are the exact columns used by the final scorer.
        old = prior[:, :, [0, 3, 4, 8, 9, 12, 13, 14, 15, 16, 17]].astype("float32")
        np.savez_compressed(out / (tag + ".npz"), candidates=pool["c"].astype("uint16"),
                            ref_ids=pool["rid"].astype("int16"), retrieval=pool["x"].astype("float16"),
                            document=np.load(search / (tag + "el.npy")),
                            review=np.load(search / (tag + "ref.npy")), prior=old)
    new = np.load(full / "boundary.npz")
    dense = np.load(full / "dense89.npz")["c"][20000:]
    np.savez_compressed(out / "encoder_update.npz", dense=dense.astype("uint16"),
                        rows=new["a"], columns=new["k"], logits=new["sc"])
    for src, dest in [("linear83.npy", "linear.npy"), ("tree83.txt", "lambdarank.txt")]:
        shutil.copyfile(search / "extra" / src, out / dest)
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(out.iterdir()) if f.suffix in {".txt", ".npy", ".npz"}}
    (out / "manifest.json").write_text(json.dumps(files, indent=2)+"\n", encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.research_root, args.destination)
