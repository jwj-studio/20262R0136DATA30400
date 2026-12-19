"""Reproduce DATA304 predictions from frozen candidate and encoder intermediates."""
import argparse
import os
from pathlib import Path
import random

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "5")

import numpy as np

from src import data, features, joint, ranking


def seed_everything():
    random.seed(42)
    np.random.seed(42)
    try:
        import torch
    except ImportError:
        return  # CPU scoring does not call PyTorch.
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["joint", "full", "83A"], default="joint")
    parser.add_argument("--refit", action="store_true", help="Retrain both final rankers")
    parser.add_argument("--output", type=Path, help="Override the output CSV path")
    parser.add_argument("--evaluate", action="store_true", help="Run five-fold validation of 83A")
    parser.add_argument("--inference", action="store_true", help="GPU inference from course data and Drive_Weight")
    parser.add_argument("--release", type=Path, default=data.ROOT.parent / "data/project_release")
    parser.add_argument("--download", action="store_true", help="Fetch missing weights before --inference")
    parser.add_argument("--weights", type=Path, default=data.ROOT.parent / "Drive_Weight")
    parser.add_argument("--work-dir", type=Path, default=data.ROOT.parent / "inference_89joint")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted inference run")
    args = parser.parse_args()
    if args.inference:
        if args.refit or args.evaluate or args.variant != "joint":
            parser.error("--inference supports only the frozen joint model")
        from inference import infer
        infer(args)
        return
    if args.download:
        parser.error("--download requires --inference")
    if args.resume:
        parser.error("--resume requires --inference")
    seed_everything()
    data.verify_inputs()
    inputs = data.load("metadata")
    if args.evaluate:
        from src.evaluate import evaluate
        evaluate(inputs)
        return
    pool = data.load("test")
    print("Building 61 features per candidate", flush=True)
    x = features.build(inputs, pool, "test")
    models = ranking.fit(*ranking.training_data(inputs)) if args.refit else ranking.load_rankers()
    base = ranking.score(x, pool["ref_ids"] >= 0, models)
    result = base
    if args.variant != "83A":
        result = joint.full_update(base, pool, data.load("encoder_update"))
    if args.variant == "joint":
        print("Fitting the metadata classifier and scoring all queries together", flush=True)
        result = result + joint.joint_scores(inputs, pool, base) - base
    pred = data.select(pool["candidates"], result)
    name = "2022320325_final" if args.variant == "joint" else args.variant
    path = args.output or data.ROOT / "outputs" / (name + ".csv")
    digest = data.write_csv(path, inputs, pred)
    print(path, digest)
    if digest != data.EXPECTED[args.variant]:
        raise RuntimeError("CSV differs from the reference. Check library versions and input files.")


if __name__ == "__main__":
    main()
