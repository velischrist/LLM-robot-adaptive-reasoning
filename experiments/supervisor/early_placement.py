"""Matched actions immediately before a native program's first placement move."""

import argparse
import json
from math import dist
from pathlib import Path
from statistics import mean

import numpy as np

from .collect import ACTIONS, collect
from .opportunity_pilot import ROOT
from .pilot import save
from .trajectory import Plan


OUT = Path(__file__).with_name("early_placement_results")
PARENTS = OUT / "prefixes"
INDEX = 3
CASES = ("ordinary", "stale")


def read(path):
    return json.loads(path.read_text())


def source():
    return read(ROOT / "stale-8.json")


def initial():
    original = source()
    return Plan(original["blocks"][0]["code"], original["generations"][0]["response_id"])


class PrefixSaved(Exception):
    pass


def prepare(case, seed, samples):
    key = f"{case}-{seed}-continue"
    path = PARENTS / f"{key}.json"
    if path.exists():
        return read(path)
    tape_path = PARENTS / f"{key}-tape.json"
    if samples and not tape_path.exists():
        save(tape_path, dict(prompt_version=2, decisions=[], turns=[], perception=samples))

    def inspect(low, i, start, tape):
        if i != INDEX:
            return
        z = tape["decisions"][-1]["z"]
        assert z["pending"]["tool"] == "goto_pose" and z["previous_call"]["tool"] == "close_gripper"
        red, green, grasp = (np.array(p["result"][0]) for p in tape["perception"])
        target = np.array(z["pending"]["xyz"])
        # The program shifts the hand by cached green minus cached red in XY.
        np.testing.assert_allclose((target - grasp + red)[:2], green[:2], atol=1e-8)
        sim = low.robosuite_env
        held = bool(sim._check_grasp(gripper=sim.robots[0].gripper, object_geoms=sim.cubeA))
        cubes = low.get_observation()["cube_poses"]
        # Estimate where the held cube would land with the present hand-to-cube
        # offset; this evaluator diagnostic is never added to either prompt.
        projected = target[:2] + np.array(cubes["primary"][:2]) - z["gripper"]["xyz"][:2]
        gap = 100 * dist(projected, cubes["secondary"][:2])
        before = tape["decisions"][1]["z"]["cubes"]["green"]
        now = z["cubes"]["green"]
        visible = before["visible"] and now["visible"]
        movement = 100 * dist(now["xyz"][:2], before["xyz"][:2]) if visible else None
        travel = 100 * dist(z["gripper"]["xyz"][:2], target[:2])
        eligible = held and visible and travel >= 4 and (
            (case == "ordinary" and movement <= 2 and gap <= 2.5) or
            (case == "stale" and movement >= 3.5 and gap >= 3.5))
        audit = dict(red_grasped=held, green_visible=visible, visible_green_change_cm=movement,
                     projected_gap_cm=gap, pending_horizontal_travel_cm=travel, eligible=bool(eligible))
        save(path, dict(start=start, tape=tape, audit=audit, source=initial().source))
        raise PrefixSaved

    try:
        collect(case, seed, "continue", 0, output=PARENTS, fixed_initial=initial(), inspect_decision=inspect)
    except PrefixSaved:
        return read(path)
    raise RuntimeError(f"No placement checkpoint for {key}")


def screen():
    PARENTS.mkdir(parents=True, exist_ok=True)
    candidates, selected = [], []
    for seed in (8, *range(28, 48)):
        samples = []
        if seed == 8:
            samples = [{k: p[k] for k in ("name", "arguments", "state", "step", "result")}
                       for p in source()["tools"][:4] if "result" in p]
        ordinary = prepare("ordinary", seed, samples)
        shifted = prepare("stale", seed, ordinary["tape"]["perception"])
        assert ordinary["tape"]["perception"] == shifted["tape"]["perception"]
        assert ordinary["start"] == shifted["start"]
        pending = lambda p: p["tape"]["decisions"][INDEX]["z"]["pending"]
        assert pending(ordinary) == pending(shifted)
        candidates.append(dict(seed=seed, ordinary=ordinary["audit"], stale=shifted["audit"]))
        if ordinary["audit"]["eligible"] and shifted["audit"]["eligible"]:
            selected.append(seed)
        save(OUT / "selection.json", dict(selected=selected, screened=candidates))
        print("SCREEN", candidates[-1], flush=True)
        if len(selected) == 3:
            return
    raise RuntimeError("Fewer than three eligible pairs in the screening range")


def run(limit):
    seeds = read(OUT / "selection.json")["selected"]
    assert len(seeds) == 3
    for rotation in range(3):
        for j, seed in enumerate(seeds):
            for case in (CASES if (rotation+j) % 2 == 0 else CASES[::-1]):
                action = ACTIONS[(rotation+j) % 3]
                collect(case, seed, "continue", limit, (INDEX, action), output=OUT,
                        parent_directory=PARENTS, fixed_initial=initial())


def summarize():
    selection = read(OUT / "selection.json")
    rows = []
    ids = set()
    for case in CASES:
        for seed in selection["selected"]:
            key = f"{case}-{seed}-continue"
            parent = read(PARENTS / f"{key}.json")
            for action in ACTIONS:
                path = OUT / f"{key}-d{INDEX}-{action}.json"
                item = read(path)
                tr = item["trace"]
                branch = item["tape"]["decisions"][INDEX]
                original = parent["tape"]["decisions"][INDEX]
                assert all(branch[k] == original[k] for k in ("state", "z", "step"))
                assert item["prompt_version"] == 2 and branch["action"] == action
                assert all(d["choice"] == "continue" for d in tr["decisions"][INDEX+1:])
                elapsed = sum(d["dt_ns"] for d in tr["decisions"][INDEX:])/1e9
                assert elapsed == item["from_decision_s"]
                events = [e for e in tr["timing"]["events"] if e["category"] == "automatic_replan"]
                turns = item["tape"]["turns"]
                feedback_count = sum(p["stage"] == "automatic_replan" for p in tr["plans"])
                assert feedback_count == sum(not e.get("cached", False) for e in events)
                assert len(turns) == feedback_count + int(action != "continue")
                for t in turns:
                    assert t["id"] not in ids
                    ids.add(t["id"])
                rows.append(dict(case=case, seed=seed, action=action, success=tr["success"], seconds=elapsed,
                                 endpoint=tr["status"], feedback=feedback_count,
                                 feedback_seconds=sum(e["end_ns"]-e["start_ns"] for e in events)/1e9,
                                 report=path.name))
    save(OUT / "summary.json", dict(rows=rows, model_responses=len(ids)))
    lines = ["# Before the placement move", "",
             "One attempt per action per eligible layout. Success is the physical stack at the native endpoint. "
             "Mean seconds start when the checkpoint observation is ready and include failed attempts, "
             "all remaining motion, perception, inference and automatic feedback.", "",
             "| Condition | Initial choice | Stacked | Mean seconds | Mean automatic feedback seconds | Automatic feedback turns |",
             "|---|---|---:|---:|---:|---:|"]
    for case in CASES:
        for action in ACTIONS:
            group = [r for r in rows if r["case"] == case and r["action"] == action]
            print(case, action, sum(r["success"] for r in group), len(group),
                  round(mean(r["seconds"] for r in group), 1), sum(r["feedback"] for r in group))
            label = "Shifted" if case == "stale" else "Ordinary"
            lines.append(f"| {label} | {action.replace('_',' ').title()} | {sum(r['success'] for r in group)}/{len(group)} | "
                         f"{mean(r['seconds'] for r in group):.1f} | {mean(r['feedback_seconds'] for r in group):.1f} | "
                         f"{sum(r['feedback'] for r in group)} |")
    lines.extend(["", "## Individual continuations", "",
                  "| Layout | Condition | Continue | Quick Fix | Replan |", "|---|---|---|---|---|"])
    for seed in selection["selected"]:
        for case in CASES:
            samples = [r for r in rows if (r["seed"], r["case"]) == (seed, case)]
            cells = [f"[{'Stacked' if r['success'] else 'Failed'}, {r['seconds']:.1f} s]({r['report']})" for r in samples]
            lines.append(" | ".join([f"| {seed}", "Shifted" if case == "stale" else "Ordinary", *cells]) + " |")
    lines.extend(["", "## What was held constant", "",
                  "All trials use the same unedited [native initial program](../opportunity_results/stale-8.json) "
                  "originally generated for training layout 8. It measures both cubes, samples a grasp on red, "
                  "closes the fingers and computes the placement from the cached green position and grasp offset. "
                  "Each ordinary/shifted pair shares the layout, pre-shift perception samples and pending movement. "
                  "Training seed 8 reuses its archived prefix measurements. Subsequent layouts have fresh measurements. "
                  "At decision 3 the hand still holds red. The three actions within a condition match in simulator state "
                  "and supervisor observation. All later pending calls use Continue. Native feedback follows block exits "
                  "and errors until FINISH, the block limit or the simulator horizon.", "",
                  "Before requesting any model responses we screened layout 8 followed by training seeds from 28 upwards. "
                  "Both conditions must have a physical grasp, visible green before and after the close, and at least "
                  "4 cm of horizontal hand travel pending. Camera-estimated green displacement and projected placement "
                  "error must be at most 2 and 2.5 cm for the control, respectively, and each at least 3.5 cm for the shift. "
                  "The evaluator projects the held cube's XY position using the commanded hand translation. These checks "
                  "select layouts and are never sent to the planners. This estimates recovery conditional on a held cube "
                  "and a cached placement target.", "",
                  f"Screened {len(selection['screened'])} layout pairs, used {len(selection['selected'])} and obtained "
                  f"{len(ids)} new model responses. [Screening record](selection.json) · [Trial measurements](summary.json) · "
                  "[Experiment driver](../early_placement.py) · [Simulator and model setup](../targeted_results/README.md#setup)", "",
                  "## Reproduction", "",
                  "Use CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed` with the project camera patch, "
                  "robosuite revision `97292732ed909ac3ae116579fb768607034a4dbd`, the checkpoint IK service, "
                  "SAM3, and Contact-GraspNet seeded once with 1. Run serially from the CaP-X checkout. "
                  "Quick Fix uses low effort and Replan uses the native client defaults. Initial code and prefix "
                  "replay are outside the reported clock. The selection, generation bank and per-trial tapes are "
                  "saved so that the original sampled grasps and model responses can be inspected.", "",
                  "```bash", "python -m experiments.supervisor.early_placement screen",
                  "python -m experiments.supervisor.early_placement run --limit 72",
                  "python -m experiments.supervisor.early_placement summary", "```", ""])
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "run", "summary"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "screen":
        screen()
    elif args.stage == "run":
        run(args.limit)
    else:
        summarize()
