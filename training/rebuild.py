"""Validate the training sources or run the optional upstream GPU workflow."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from workflow import BASE, CONTEXT, DOC, PAIRS, PROXY, REVIEW, ROOT, commands


def source_map():
    """Map the readable source layout to paths expected by the research scripts."""
    source = ROOT / "stages"
    layout = json.loads((ROOT / "layout.json").read_text(encoding="utf-8"))
    mapped = {}
    for stage, destination in layout.items():
        directory = source / stage
        files = sorted(directory.glob("*.py"))
        if not files:
            raise FileNotFoundError(f"No scripts found in {directory}")
        for script in files:
            target = ROOT / "outputs" / destination / script.name
            if not target.resolve().is_relative_to((ROOT / "outputs").resolve()):
                raise ValueError(f"Invalid runtime path for {script}")
            if target in mapped:
                raise ValueError(f"Two scripts map to {target}")
            compile(script.read_bytes(), str(script), "exec")
            mapped[target] = script
    missing = set(source.rglob("*.py")) - set(mapped.values())
    if missing:
        raise ValueError(f"Unmapped source files: {missing}")
    return mapped


def validated_plan(mapping):
    plan = []
    for folder, job in commands():
        name, *args = job.split()
        script = folder / (name + ".py")
        if script not in mapping:
            raise FileNotFoundError(script)
        params = [str(ROOT) if arg == "ROOT" else arg for arg in args]
        plan.append((script, params))
    return plan


def stage_sources(mapping):
    """Materialize only source files, preserving existing checkpoints and caches."""
    for target, source in mapping.items():
        if target.is_symlink() or (target.exists() and target.read_bytes() != source.read_bytes()):
            raise FileExistsError(f"Conflicting runtime file: {target}. Use a clean working copy.")
    for target, source in mapping.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())


def preflight():
    manifest = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = ROOT / relative
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Input differs from the training run: {path}")


def execute(mapping, plan):
    preflight()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training only")
    stage_sources(mapping)
    paths = [DOC, BASE, DOC / "review57", ROOT, PROXY, CONTEXT, REVIEW, PAIRS]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONHASHSEED="42",
               HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="3",
               OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    for name in ("attr51", "review55", "expand52", "full49", "category43"):
        (DOC / name).mkdir(exist_ok=True)
    for index, (script, args) in enumerate(plan, 1):
        print(f"[{index}/{len(plan)}]", mapping[script].relative_to(ROOT), *args, flush=True)
        subprocess.run([sys.executable, "-u", script.name, *args],
                       cwd=script.parent, env=env, check=True)
    subprocess.run([sys.executable, str(ROOT.parent / "scripts/export_artifacts.py"),
                    str(ROOT), str(ROOT / "regenerated")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run the complete GPU research schedule")
    mode.add_argument("--prepare", action="store_true", help="Stage sources only, without training")
    mode.add_argument("--list", action="store_true", help="Print individual commands in execution order")
    args = parser.parse_args()
    mapping = source_map()
    plan = validated_plan(mapping)
    counts = Counter(p.relative_to(ROOT / "stages").parts[0] for p in mapping.values())
    for stage, count in sorted(counts.items()):
        print(f"{stage:<26} {count:>3} files")
    print(f"Checked {len(mapping)} source files and {len(plan)} top-level jobs.")
    if args.list:
        for index, (script, params) in enumerate(plan, 1):
            print(f"[{index:03}]", mapping[script].relative_to(ROOT), *params)
    elif args.prepare:
        stage_sources(mapping)
        print("Runtime sources ready. No training was started.")
    elif args.execute:
        execute(mapping, plan)


if __name__ == "__main__":
    main()
