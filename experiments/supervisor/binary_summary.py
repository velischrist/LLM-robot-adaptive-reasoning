"""Verify the paired binary pilot and report end-to-end outcomes."""

import json
from statistics import mean

from .binary_comparison import CASES, OUT, SEEDS
from .gonogo import verdict
from .pilot import digest, save


def main():
    pairs = []
    initial_ids, programs, response_ids = set(), set(), set()
    for seed in SEEDS:
        shared = None
        for case in CASES:
            pair = {}
            for arm in ("native", "rule"):
                name = f"{case}-{seed}-{arm}"
                row = json.loads((OUT / f"{name}.json").read_text())
                tape = json.loads((OUT / f"{name}-tape.json").read_text())
                assert row["turns"] == tape["turns"] and row["turns"][0]["stage"] == "initial"
                assert abs(row["total_s"] - row["measured_s"] - sum(row["replay_adjustment_s"].values())) < 1e-5
                signature = (row["start"], row["initial_id"], row["initial_program"], row["turns"][0]["request"])
                if shared is None:
                    shared = signature
                assert shared == signature
                for t in row["turns"]:
                    bank = json.loads((OUT / "generations" / f"{t['key']}-{t['request']}.json").read_text())
                    assert bank["reply"]["id"] == t["id"] and bank["seconds"] == t["seconds"]
                    response_ids.add(t["id"])
                initial_ids.add(row["initial_id"])
                programs.add(digest(row["initial_program"]))
                automatic = [t for t in row["turns"] if t["stage"] == "automatic"]
                interventions = [t for t in row["turns"] if t["stage"] == "supervisor"]
                assert len(interventions) == len(row["warnings"])
                pair[arm] = dict(success=row["success"], seconds=row["total_s"],
                                 initial_seconds=row["turns"][0]["seconds"],
                                 feedback_seconds=sum(t["seconds"] for t in automatic),
                                 feedback=len(automatic), interventions=len(interventions),
                                 divergence=row["first_divergence"], final_state=row["final_state"],
                                 report=name+".json")
            pair.update(seed=seed, case=case)
            if pair["rule"]["divergence"] is None:
                assert pair["native"]["final_state"] == pair["rule"]["final_state"]
                assert pair["native"]["success"] == pair["rule"]["success"]
            pairs.append(pair)
    assert len(initial_ids) == len(SEEDS) and len(programs) > 1
    labels = {"ordinary":"Ordinary", "stale":"Shifted", "both":"Overall"}
    lines = ["# Camera rule versus native CaP-X", "",
             "Seconds cover the entire episode after reset, including initial planning, perception, motion, early Replans, "
             "and all automatic feedback. Success is the physical stack at the endpoint. Means include failures.", "",
             "| Condition | Episodes per arm | Native stacked | Native mean s | Rule stacked | Rule mean s | Episodes interrupted |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for case in (*CASES, "both"):
        group = [p for p in pairs if case == "both" or p["case"] == case]
        stats = {a: dict(stacked=sum(p[a]["success"] for p in group),
                         mean_s=mean(p[a]["seconds"] for p in group),
                         initial_mean_s=mean(p[a]["initial_seconds"] for p in group),
                         feedback=sum(p[a]["feedback"] for p in group),
                         feedback_mean_s=mean(p[a]["feedback_seconds"] for p in group))
                 for a in ("native","rule")}
        n, r = stats["native"], stats["rule"]
        hits = sum(bool(p["rule"]["interventions"]) for p in group)
        lines.append(f"| {labels[case]} | {len(group)} | {n['stacked']}/{len(group)} | {n['mean_s']:.1f} | "
                     f"{r['stacked']}/{len(group)} | {r['mean_s']:.1f} | {hits} |")
        groups[case] = dict(**stats, episodes=len(group), hits=hits)
    g = groups["both"]
    practical, _ = verdict(g["hits"], g["native"]["stacked"], g["rule"]["stacked"],
                           g["native"]["mean_s"], g["rule"]["mean_s"])
    divergences = [p for p in pairs if p["rule"]["divergence"] not in (None, "camera rule interrupted")]
    lines.extend(["", f"Practical pilot criterion: **{practical}**. {len(divergences)} pairs diverged before an early Replan. "
                  f"The experiment used {len(initial_ids)} native initial responses, {len(programs)} distinct initial programs, "
                  f"and {len(response_ids)} distinct model responses including feedback.", "",
                  "| Layout | Condition | Native outcome and total | Rule outcome and total | Early Replans | Native / rule automatic calls |",
                  "|---:|---|---|---|---:|---:|"])
    for p in pairs:
        def result(a):
            r = p[a]
            return f"[{'stacked' if r['success'] else 'failed'}, {r['seconds']:.1f} s]({r['report']})"
        lines.append(f"| {p['seed']} | {labels[p['case']]} | {result('native')} | {result('rule')} | "
                     f"{p['rule']['interventions']} | {p['native']['feedback']} / {p['rule']['feedback']} |")
    diagnostic_path = OUT / "intervention-check.json"
    if diagnostic_path.exists():
        lines.extend(["", "## Physical checks during the interrupted episodes", "",
                      "| Shifted layout | Red grasped at interruption | Stacked immediately after release | Stacked after retreat | Stacked at endpoint |",
                      "|---:|---|---|---|---|"])
        for item in json.loads(diagnostic_path.read_text()):
            pair = next(p for p in pairs if p["seed"] == item["seed"] and p["case"] == item["case"])
            samples = {s["stage"]: s for s in item["samples"]}
            retreat = samples.get("after first retreat")
            lines.append(f"| {item['seed']} | {samples['before interruption']['red_grasped']} | "
                         f"{samples['after first release']['physical_stack']} | "
                         f"{retreat['physical_stack'] if retreat else 'unmeasured'} | {pair['rule']['success']} |")
        lines.extend(["", "The offline replays verified the saved interruption and final simulator states and all "
                      "model response IDs. These diagnostic measurements were available only to the evaluator. "
                      "[Physical measurements](intervention-check.json)"])
    lines.extend(["", "[Frozen rule and pilot criteria](PROTOCOL.md) · [Paired records and timing breakdown](summary.json) · "
                  "[Driver](../binary_comparison.py) · [Rule source](../camera_rule.py)", "",
                  "CaP-X 53e9966d7a8e2fa7494676772bccc35280f5c0ed with the project camera patch, "
                  "robosuite 97292732ed909ac3ae116579fb768607034a4dbd. Native Gemini 3.1 Pro Preview settings. "
                  "PCG64 layout seeds 34–39, disturbance direction seed layout minus one, grasp service seeded once with 1. "
                  "Runs were serial, native first within each pair, with condition order alternating by layout. "
                  "The native arm used upstream _run_single_trial; the rule ran online from reset with record_episode. "
                  "Both charge original model and perception latency on exact prefix replay. Reproduce in the "
                  "[simulator environment](../README.md) using python -m experiments.supervisor.binary_comparison --limit 84 "
                  "and python -m experiments.supervisor.binary_summary.", ""])
    save(OUT / "summary.json", dict(groups=groups, practical_criterion=practical, pairs=pairs,
                                    distinct_programs=len(programs), distinct_responses=len(response_ids)))
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
