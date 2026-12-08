"""Summarize paired training branches and complete held-out policy comparisons."""

import argparse
import json
from itertools import combinations

import numpy as np

from .transport_learning import METHODS, ROOT, T_REF
from .transport_evaluation import SPLITS


def read(path):
    return json.loads(path.read_text())


def training():
    rows = []
    for path in sorted(ROOT.glob("*-continue.json")):
        if int(path.name.split("-")[1]) >= 100:
            continue
        control = read(path)
        case, seed = control["case"], control["seed"]
        arms = [("continue","first",0),("first","twice",1)]
        for base, alt, stage in arms:
            parent = ROOT / f"{case}-{seed}-{base}.json"
            if not parent.exists():
                continue
            left = read(parent)
            if len(left["carries"]) <= stage:
                if stage == 0:
                    rows.append(dict(seed=seed,case=case,stage=stage,eligible=False))
                continue
            branch = ROOT / f"{case}-{seed}-{alt}.json"
            witness = left["carries"][stage]
            entry = dict(seed=seed,case=case,stage=stage,eligible=True,symbol=witness["symbol"])
            if branch.exists():
                right = read(branch)
                assert right["carries"][stage] == witness
                for arm, outcome in (("continue",left),("replan",right)):
                    suffix = outcome["decisions"][witness["index"]:]
                    assert suffix[0]["choice"] == arm
                    entry[arm] = dict(success=outcome["success"],remaining_s=sum(x["charged_s"] for x in suffix))
                c,r = entry["continue"],entry["replan"]
                entry["delta_utility"] = int(r["success"]) - int(c["success"]) - .1*(r["remaining_s"]-c["remaining_s"])/T_REF
            rows.append(entry)
    return rows


def layout_intervals(layout_values, fields):
    """Resample independent layouts, keeping paired conditions and policies together."""
    data = np.asarray(layout_values, dtype=float)
    if len(data) == 1:
        return {key: dict(mean=float(value), interval=None)
                for key, value in zip(fields, data[0], strict=True)}
    rng = np.random.default_rng(238)
    indices = rng.integers(len(data), size=(10000, len(data)))
    lower, upper = np.quantile(data[indices].mean(axis=1), [.025, .975], axis=0)
    return {key: dict(mean=float(mean), interval=[float(lo), float(hi)])
            for key, mean, lo, hi in zip(fields, data.mean(axis=0), lower, upper, strict=True)}


def evaluation(split, seeds=None):
    result = {}
    seeds = SPLITS[split] if seeds is None else seeds
    baseline = read(ROOT / "validation_selection.json")["baseline"]
    for case_group in (("ordinary",),("stale",),("ordinary","stale")):
        results = {}
        for arm in ("native","continue","rule",*METHODS):
            paired = []
            for seed in seeds:
                by_case = []
                for case in case_group:
                    r,b = (read(ROOT / f"{case}-{seed}-{name}.json") for name in (arm,baseline))
                    assert r["initial_id"] == b["initial_id"] and r["start"] == b["start"]
                    ds,dt = int(r["success"]) - int(b["success"]), r["total_s"] - b["total_s"]
                    by_case.append([r["success"],r["total_s"],sum(t["stage"]=="supervisor" for t in r["turns"]),
                                    sum(t["stage"]=="automatic" for t in r["turns"]),ds,dt,ds-.1*dt/T_REF])
                paired.append(np.mean(by_case,axis=0))
            fields = ("success","total_seconds","early_calls","automatic_calls","delta_success","delta_seconds","delta_utility")
            results[arm] = layout_intervals(paired, fields)
        result["+".join(case_group)] = results
    return result


def first_difference(left, right):
    """Identify the first differing choice on shared public execution history."""
    for i, (a, b) in enumerate(zip(left["decisions"], right["decisions"])):
        x, y = a["observation"], b["observation"]
        for field in ("gripper", "previous_call", "previous_call_returned", "pending"):
            assert x[field] == y[field], (left["arm"], right["arm"], i, field)
        for color in ("red", "green"):
            for field in ("xyz", "visible"):
                assert x["cubes"][color][field] == y["cubes"][color][field]
        if a["choice"] != b["choice"]:
            carry = next((w for w in left["carries"] if w["index"] == i), None)
            return dict(decision=i + 1, tool=x["pending"]["tool"],
                        symbol=carry["symbol"] if carry is not None else None,
                        left=a["choice"], right=b["choice"])
    assert len(left["decisions"]) == len(right["decisions"])
    assert left["final_state"] == right["final_state"] and left["turns"] == right["turns"]
    return None


def pairwise(split, seeds=None):
    """Paired differences against native and among the three methods at fixed policies."""
    arms = ("native", "continue", "rule", *METHODS)
    pairs = [(arm, "native") for arm in arms[1:]] + list(combinations(METHODS, 2))
    records = {pair: [] for pair in pairs}
    for seed in (SPLITS[split] if seeds is None else seeds):
        for case in ("ordinary", "stale"):
            episodes = {arm: read(ROOT / f"{case}-{seed}-{arm}.json") for arm in arms}
            control, native = episodes["continue"], episodes["native"]
            assert control["turns"] == native["turns"] and control["final_state"] == native["final_state"]
            for (a, b), entries in records.items():
                left, right = episodes[a], episodes[b]
                assert left["initial_id"] == right["initial_id"] and left["start"] == right["start"]
                ds = int(left["success"]) - int(right["success"])
                dt = left["total_s"] - right["total_s"]
                entries.append(dict(seed=seed, case=case, delta_success=ds, delta_seconds=dt,
                                    first_difference=first_difference(left, control if b == "native" else right)))
    comparisons = []
    for (a, b), entries in records.items():
        # One ordinary and one shifted observation for each independent layout.
        delta = np.asarray([[r["delta_success"], r["delta_seconds"]] for r in entries]).reshape(-1, 2, 2)
        average = delta.mean(axis=1)
        utility = average[:, 0] - .1 * average[:, 1] / T_REF
        effects = layout_intervals(np.column_stack((average, utility)), ("success", "seconds", "utility"))
        sensitivity = []
        if b == "native":
            for shifted in (.2, .5):
                mixture = (1 - shifted) * delta[:, 0, :] + shifted * delta[:, 1, :]
                for penalty in (0., .1, .5):
                    score = mixture[:, 0] - penalty * mixture[:, 1] / T_REF
                    interval = layout_intervals(score[:, None], ("utility",))["utility"]
                    sensitivity.append(dict(shifted_fraction=shifted, penalty=penalty, **interval))
        comparisons.append(dict(left=a, right=b, episodes=entries, effects=effects, sensitivity=sensitivity))
    return comparisons


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("training","validation","test"))
    args=p.parse_args()
    result=training() if args.stage=="training" else evaluation(args.stage)
    print(json.dumps(result,indent=2))
