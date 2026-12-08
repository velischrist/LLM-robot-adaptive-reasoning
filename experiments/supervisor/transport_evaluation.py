"""Evaluate frozen policies in matched full episodes, sharing only identical prefixes."""

import argparse
import json
from hashlib import sha256

import numpy as np

from . import binary_comparison as batch
from .camera_rule import CameraRule
from .sequential_study import ROOT, TransportObservation, run
from .transport_learning import METHODS, Policy, T_REF

SPLITS = {"validation": (100,101,102), "test": (200,201,202,203,204,205)}


def closest_reference(case, seed, arm, sources, model):
    # Choose only by agreement with recorded actions, never by success or timing.
    best, longest = "continue", -1
    for name in sources:
        episode = batch.read(ROOT / f"{case}-{seed}-{name}.json")
        if episode is None:
            continue
        observer, rule = TransportObservation(), CameraRule()
        learner = None if arm == "rule" else Policy(model,arm)
        length = 0
        for d in episode["decisions"]:
            z = d["observation"]
            symbol = observer.symbol(z)
            if learner is None:
                action = rule(z)
            else:
                action = learner(symbol) if symbol is not None else "continue"
            if action != d["choice"]:
                break
            length += 1
        if length == len(episode["decisions"]):
            return name
        if length > longest:
            best, longest = name, length
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=SPLITS)
    parser.add_argument("--limit",type=int,required=True)
    args = parser.parse_args()
    model_path = ROOT / "policies.json"
    model_hash = sha256(model_path.read_bytes()).hexdigest()
    model = batch.read(model_path)["0.1"]
    freeze = ROOT / "validation_selection.json"
    if args.split == "test":
        assert batch.read(freeze)["model_sha256"] == model_hash
    totals = {arm:[] for arm in ("native","continue","rule",*METHODS)}
    for seed in SPLITS[args.split]:
        for case in (("ordinary","stale") if seed % 2 == 0 else ("stale","ordinary")):
            run(case,seed,"native",args.limit)
            run(case,seed,"continue",args.limit)
            sources = ["continue"]
            methods = ["rule",*METHODS]
            shift = (seed + int(case == "stale")) % len(methods)
            for arm in methods[shift:] + methods[:shift]:
                source = closest_reference(case,seed,arm,sources,model)
                learner = None if arm == "rule" else Policy(model,arm)
                run(case,seed,arm,args.limit,source,learner)
                sources.append(arm)
            for arm in totals:
                row = batch.read(ROOT / f"{case}-{seed}-{arm}.json")
                totals[arm].append(float(row["success"]) - .1*row["total_s"]/T_REF)
    means={a:float(np.mean(us)) for a,us in totals.items()}
    if args.split == "validation":
        freeze.write_text(json.dumps(dict(model_sha256=model_hash,means=means,
            primary_method=max(METHODS,key=means.get),baseline=max(("native","rule"),key=means.get)),indent=2)+"\n")
    print(args.split,means)


if __name__ == "__main__":
    main()
