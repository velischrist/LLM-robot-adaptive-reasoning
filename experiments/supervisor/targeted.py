"""Collect matched training continuations at camera-visible grasp and release decisions."""

import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path

from .collect import ACTIONS, collect
from .pilot import save


OUT = Path(__file__).with_name("targeted_results")
SEEDS = (13, 14, 15)
CASES = ("stale", "missed")
CATEGORIES = ("missed lift", "off-target placement", "aligned release")


def category(row):
    z = row["z"]
    if "empty lift" in row["flags"]:
        return "missed lift"
    if "low placement away from green" in row["flags"]:
        return "off-target placement"
    if z["pending"]["tool"] != "open_gripper" or not z["gripper"]["valid"]:
        return None
    red, green = (z["cubes"][c] for c in ("red", "green"))
    if not (red["visible"] and green["visible"]):
        return None
    r, g = red["xyz"], green["xyz"]
    if not .02 <= r[2] - g[2] <= .10 or dist(z["gripper"]["xyz"][:2], r[:2]) > .04:
        return None
    offset = dist(r[:2], g[:2])
    if offset >= .035:
        return "off-target placement"
    if offset <= .02:
        return "aligned release"
    return None


def select():
    candidates = []
    for seed in SEEDS:
        for case in CASES:
            path = OUT / f"{case}-{seed}-rule.json"
            for i, row in enumerate(json.loads(path.read_text())["tape"]["decisions"]):
                group = category(row)
                if group:
                    candidates.append(dict(seed=seed, case=case, decision=i, category=group,
                                           step=row["step"], tool=row["z"]["pending"]["tool"],
                                           original=row["action"]))
    selected = []
    seen = {c: set() for c in CATEGORIES}
    layout_use = Counter()
    for group in CATEGORIES * 2:
        options = [c for c in candidates if c["category"] == group and c["seed"] not in seen[group]]
        if options:
            picked = min(options, key=lambda c: (layout_use[c["seed"]], c["step"], c["seed"], c["case"]))
            selected.append(picked)
            seen[group].add(picked["seed"])
            layout_use[picked["seed"]] += 1
    save(OUT / "selection.json", dict(candidates=candidates, selected=selected))
    return selected


def report():
    selected = json.loads((OUT / "selection.json").read_text())["selected"]
    for cp in selected:
        i = cp["decision"]
        key = f"{cp['case']}-{cp['seed']}-rule"
        results = []
        for action in ACTIONS:
            is_parent = action == cp["original"]
            path = OUT / ((key if is_parent else f"{key}-d{i}-{action}") + ".json")
            if not path.exists():
                results.append("pending")
                continue
            row = json.loads(path.read_text())
            trace = row["trace"]
            assert trace["decisions"][i]["choice"] == action
            assert category(row["tape"]["decisions"][i]) == cp["category"]
            remaining = (trace["timing"]["total_ns"] - trace["decisions"][i]["start_ns"]) / 1e9
            results.append(f"{'stacked' if trace['success'] else 'failed'}, {remaining:.1f} s")
        print(cp["category"], key, i, *results, sep=" | ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parents", "select", "branches", "report"))
    parser.add_argument("--limit", type=int, default=0, choices=range(61), metavar="0..60")
    args = parser.parse_args()
    if args.stage == "report":
        report()
        return
    if args.stage == "parents":
        for seed in SEEDS:
            for case in CASES:
                collect(case, seed, "rule", args.limit, output=OUT)
        return
    selected = select()
    for cp in selected:
        print(cp, flush=True)
        if args.stage == "branches":
            alternatives = [a for a in ACTIONS if a != cp["original"]]
            if cp["seed"] % 2:
                alternatives.reverse()
            for action in alternatives:
                collect(cp["case"], cp["seed"], "rule", args.limit,
                        (cp["decision"], action), output=OUT)


if __name__ == "__main__":
    main()
