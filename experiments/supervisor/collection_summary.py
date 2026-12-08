"""Audit timing, endpoint labels, decisions and matched prefixes in the small batch."""

from collections import Counter
import json
import argparse

from .collect import CASES, OUT, POLICIES, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targeted", action="store_true", help="Audit the fresh matched training batch")
    args = parser.parse_args()
    directory, seeds = OUT, SEEDS
    if args.targeted:
        from . import targeted
        directory, seeds = targeted.OUT, targeted.SEEDS
    episodes = []
    branches = []
    followups = Counter()
    training_choices = Counter()
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith("-tape.json"):
            continue
        row = json.loads(path.read_text())
        if "trace" not in row:
            continue
        trace, tape = row["trace"], row["tape"]
        decisions = trace["decisions"]
        assert row["split"] == "train" and row["seed"] in seeds
        assert len(tape["decisions"]) == len(decisions)
        assert len(tape["turns"]) == len(trace["plans"])
        for plan, call in zip(trace["plans"], tape["turns"]):
            bank = directory / "generations" / f"{call['key']}-{call['request']}.json"
            reply = json.loads(bank.read_text())
            assert call["id"] == reply["reply"]["id"] and plan["cached_generation_s"] in (0., call["http_s"])
        assert trace["predecision_ns"] + sum(d["dt_ns"] for d in decisions) == trace["timing"]["total_ns"]
        assert sum(trace["timing"]["by_category_ns"].values()) == trace["timing"]["total_ns"]
        for i, (d, t) in enumerate(zip(decisions, tape["decisions"])):
            assert d["choice"] == t["action"] and d["observation"] == t["z"]
            assert d["terminal_success"] == (trace["success"] if i == len(decisions)-1 else None)
            if not row["fork"] or i >= row["fork"][0]:
                training_choices[d["choice"]] += 1
        if row["fork"]:
            i, action = row["fork"]
            parent = json.loads((directory / f"{row['case']}-{row['seed']}-{row['policy']}.json").read_text())
            original = parent["tape"]["decisions"]
            assert tape["decisions"][:i] == original[:i]
            assert tape["decisions"][i]["state"] == original[i]["state"]
            assert tape["decisions"][i]["z"] == original[i]["z"] and decisions[i]["choice"] == action
            suffix = (trace["timing"]["total_ns"] - decisions[i]["start_ns"]) / 1e9
            prefix = parent["trace"]["decisions"][i]["start_ns"] / 1e9
            assert row["from_decision_s"] == suffix and row["comparable_total_s"] == prefix + suffix
            print("FORK", path.stem, trace["success"], round(row["from_decision_s"], 1))
            branches.append(row)
        else:
            expected = "rule" if args.targeted else POLICIES[(seeds.index(row["seed"])+CASES.index(row["case"]))%3]
            assert row["policy"] == expected
            episodes.append(row)
            choices = Counter(d["choice"] for d in decisions)
            auto = sum(p["stage"] == "automatic_replan" for p in trace["plans"])
            print("EPISODE", path.stem, trace["success"], round(trace["timing"]["total_ns"]/1e9,1),
                  dict(choices), "automatic", auto)
            for i, d in enumerate(tape["decisions"][1:], 1):
                prev = decisions[i-1]["choice"]
                if prev != "continue":
                    followups[(prev, d["action"])] += 1
                    print("FOLLOWUP", row["case"], row["seed"], i, prev, d["action"], d["flags"])
    print("COVERAGE", len(episodes), "episodes", len(branches), "branches", dict(followups))
    print("TRAINING TRANSITIONS", sum(training_choices.values()), dict(training_choices))
    for case in CASES:
        group = [r for r in episodes if r["case"] == case]
        if group:
            print("CONDITION", case, sum(r["trace"]["success"] for r in group), len(group),
                  round(sum(r["trace"]["timing"]["total_ns"] for r in group)/len(group)/1e9,1))
    print("SUBMISSIONS", len(list((directory / "generations").glob("*.json"))))


if __name__ == "__main__":
    main()
