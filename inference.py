"""End-to-end test inference with a private, resumable working directory."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

import lightgbm
import numpy as np
from scipy.special import expit

from scripts.export_artifacts import load_release
from src import data, features, joint, ranking

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / "training"
STEPS = ROOT / "inference_steps"
B = "36_bert_electra_only"
M = "37_roberta"
D = "39_joint_aspect"
C = D + "/mining61"
U = D + "/warm67"
L = D + "/expand72"
P = L + "/review73"
A = L + "/search78"
F = "final89"


def schedule():
    # Only test inference. The original scripts read paths relative to __file__.
    for directory, jobs in [
        (B, "bm;tokens;dense;views;score electra test"),
        (M, "prepare;model test"),
        (D, "retrieve40 test;newpool test;views40 test;el40 test;rob40 test;alternate test"),
        (D, "cache43;test43 exp43;gnn52 test;pool52 test;feat52 test"),
        (D, "side52 test attr;side52 test branch;views52 test;el52 test;rob52 test;alt52 test;score52 test"),
        (D, "cache55 train doc test;pairs55 test;attention55 test"),
        (C, "context65 test;score65 test"),
        (U, "settings"),
        (L, "enc72;retrieve72 test;ce72;rob72 test"),
        (P, "learn73;tokens75;cross75;prior_test"),
        (A, "vectors;bm;search test;shortlist"),
        (F, "train89"),
    ]:
        for job in jobs.split(";"):
            yield directory, job


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_files(work, release, weights):
    for rel, expected in json.loads((TRAINING / "inputs.json").read_text()).items():
        if not rel.startswith("data/"):
            continue
        target = work / rel
        source = release / target.name
        if digest(source) != expected:
            raise ValueError(f"Unexpected course file {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # Trust the manifest included with the code, never code from the archive.
    manifest = json.loads((STEPS / "weights.json").read_text())
    for name, entry in manifest.items():
        if "members" not in entry:
            if digest(weights / name) != entry["sha256"]:
                raise ValueError(name)
            shutil.copyfile(weights / name, work / name)
            continue
        with zipfile.ZipFile(weights / name) as z:
            if sorted(z.namelist()) != sorted(entry["members"]):
                raise ValueError(f"Wrong archive contents in {name}")
            for key, spec in entry["members"].items():
                target = work / key
                if not target.resolve().is_relative_to(work):
                    raise ValueError(key)
                if not target.exists() or target.stat().st_size != spec["bytes"]:
                    z.extract(key, work)
                if digest(target) != spec["sha256"]:
                    raise ValueError(f"Corrupt checkpoint {target}")
    out = work / "outputs"
    shutil.copyfile(TRAINING / "utils.py", work / "utils.py")
    for stage, dest in json.loads((TRAINING / "layout.json").read_text()).items():
        (out / dest).mkdir(parents=True, exist_ok=True)
        for f in (TRAINING / "stages" / stage).glob("*.py"):
            alternate = STEPS / f.name
            shutil.copyfile(alternate if alternate.exists() else f, out / dest / f.name)
    shutil.copyfile(STEPS / "prior_test.py", out / P / "prior_test.py")
    for directory, job in schedule():
        if not (out / directory / (job.split()[0] + ".py")).is_file():
            raise FileNotFoundError(job)


def execute(work, directory, job):
    out = work / "outputs"
    paths = [out / D, out / B, out / D / "review57", work, out / U, out / C, out / L, out / P]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONHASHSEED="42",
               HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="3",
               OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    name, *args = job.split()
    subprocess.run([sys.executable, "-u", name + ".py", *args], cwd=out / directory,
                   env=env, check=True)


class Matcher:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as archive:
            self.params = dict(archive)

    def predict_proba(self, x):
        h = x.copy()
        h -= self.params["mean"]
        h /= self.params["scale"]
        for i in range(3):
            h = h @ self.params[f"W{i}"]
            h += self.params[f"b{i}"]
            if i < 2:
                np.maximum(h, 0, out=h)
        p = expit(h.ravel())
        return np.column_stack([1 - p, p])


def rank(work):
    out = work / "outputs"
    search = out / A
    inputs = load_release(work / "data/project_release")
    with np.load(out / U / "split67.npz") as split:
        np.testing.assert_array_equal(inputs["gold"], split["gold"])
        inputs["order"] = split["o"].astype("uint8")
    with np.load(search / "testshort.npz") as f, np.load(search / "testprior.npz") as prior:
        pool = dict(candidates=f["c"].astype("uint16"), ref_ids=f["rid"].astype("int16"),
                    retrieval=f["x"].astype("float16"), document=np.load(search / "testel.npy"),
                    review=np.load(search / "testref.npy"),
                    prior=prior["features"][:, :, [0,3,4,8,9,12,13,14,15,16,17]].astype("float32"))
    x = features.build(inputs, pool, "test")
    models = np.load(search / "extra/linear83.npy"), lightgbm.Booster(
        model_str=(search / "extra/tree83.txt").read_text(encoding="utf8"))
    scores = ranking.score(x, pool["ref_ids"] >= 0, models)
    return inputs, pool, scores


def finish(work, output):
    full = work / "outputs" / F
    inputs, pool, base = rank(work)
    np.savez(full / "base_scores.npz", c=pool["candidates"], scores=base)
    execute(work, F, "score89")
    with np.load(full / "boundary.npz") as f, np.load(full / "dense89.npz") as dense:
        update = dict(dense=dense["c"][20000:].astype("uint16"), rows=f["a"],
                      columns=f["k"], logits=f["sc"])
    result = joint.full_update(base, pool, update)
    result = result + joint.joint_scores(inputs, pool, base, Matcher(work / "10_matcher.npz")) - base
    actual = data.write_csv(output, inputs, data.select(pool["candidates"], result))
    print(output, actual, flush=True)
    if actual != data.EXPECTED["joint"]:
        raise RuntimeError("The generated CSV differs from the reference. Inspect the stage logs.")


def infer(args):
    import torch
    if not __debug__:
        raise RuntimeError("Run Python without -O so stage assertions are enabled")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required for inference")
    work = args.work_dir.resolve()
    marker = work / "progress.json"
    plan = list(schedule())
    if args.resume:
        done = json.loads(marker.read_text())
        if done != [list(x) for x in plan[:len(done)]]:
            raise ValueError("Progress belongs to another inference plan")
    else:
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            raise FileExistsError(f"Use an empty work directory or --resume for {work}")
        done = []
    if args.download:
        from scripts.download_weights import download
        for rel in json.loads((TRAINING / "inputs.json").read_text()):
            source = args.release / Path(rel).name
            if rel.startswith("data/") and not source.is_file():
                raise FileNotFoundError(f"Missing course file {source}")
        download(args.weights)
    if not args.resume:
        marker.write_text("[]")
    print("Checking course inputs and weights", flush=True)
    stage_files(work, args.release.resolve(), args.weights.resolve())
    for directory, job in plan[len(done):]:
        print(f"[{len(done)+1}/{len(plan)}] {directory} {job}", flush=True)
        execute(work, directory, job)
        done.append([directory, job])
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, indent=2))
        tmp.replace(marker)
    finish(work, args.output or data.ROOT / "outputs/89joint_inference.csv")
