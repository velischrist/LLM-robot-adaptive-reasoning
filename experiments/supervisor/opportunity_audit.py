"""Screen saved pre-motion observations and cross-check candidates in the evaluator log."""

import json
import numpy as np

from .opportunity_pilot import ROOT, signals
from .hook import MOTIONS
from .pilot import save


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def visible_flags(z, at_close):
    flags = signals(z, at_close)
    if not at_close or not all(p["visible"] for obs in (z, at_close) for p in obs["cubes"].values()):
        return flags
    old = {c: p["xyz"] for c, p in at_close["cubes"].items()}
    xyz = {c: p["xyz"] for c, p in z["cubes"].items()}
    start, grip = at_close["gripper"]["xyz"], z["gripper"]["xyz"]
    nearest = min(old, key=lambda c: distance(start, old[c]))
    if distance(start, old[nearest]) <= .055:
        if (distance(grip, start) >= .07 and distance(xyz[nearest], old[nearest]) < .025
                and distance(grip, xyz[nearest]) > .06):
            flags.append("grasped object left behind")
        if (nearest == "red" and z["pending"]["tool"] == "open_gripper"
                and distance(grip, xyz["red"]) <= .055
                and distance(xyz["red"][:2], xyz["green"][:2]) > .035):
            flags.append("red release off target")
    return flags


def candidates(log):
    found = []
    grasp = None
    for m in log["motions"]:
        z = m["observation"]
        grip, call = z["gripper"]["xyz"], z["pending"]
        flags = visible_flags(z, grasp["observation"] if grasp else None)
        # Cross-check using simulator truth only after screening.
        true = m["evaluation_xyz"]
        supported = []
        for flag in flags:
            if flag == "close away from both cubes":
                yes = min(distance(grip[:2], p[:2]) for p in true.values()) > .045
            elif flag in ("red release off target", "release away from green"):
                yes = distance(grip, true["red"]) <= .06 and distance(true["red"][:2], true["green"][:2]) > .035
            elif flag == "low placement away from green":
                yes = distance(call["xyz"][:2], true["green"][:2]) > .035
            elif flag == "empty lift":
                before = grasp["evaluation_xyz"]
                yes = (max(distance(true[c], before[c]) for c in true) < .025
                       and min(distance(grip, p) for p in true.values()) > .06)
            else:
                old = grasp["observation"]
                nearest = min(true, key=lambda c: distance(old["gripper"]["xyz"], old["cubes"][c]["xyz"]))
                yes = (distance(true[nearest], grasp["evaluation_xyz"][nearest]) < .025
                       and distance(grip, true[nearest]) > .06)
            if yes:
                supported.append(flag)
        if flags:
            b = log["blocks"][m["block"]-1]
            close = m if call["tool"] == "close_gripper" else grasp
            found.append(dict(index=m["index"], block=m["block"], close=close["index"] if close else None,
                              flags=flags, supported=supported, unfinished=not b["task_completed"],
                              lead_s=b["end_s"]-m["at_s"]))
        if call["tool"] == "close_gripper":
            grasp = m
        elif call["tool"] == "open_gripper":
            grasp = None
    return found


def green_regrasp_check(log):
    """Second look at task progress using only preceding and current camera/hand data."""
    green_cleared = False
    result = []
    preceding_sample = []
    sample = None
    for tool in log["tools"]:
        if tool["name"] == "sample_grasp_pose":
            sample = tool["arguments"]["object_name"]
        if tool["name"] in MOTIONS:
            preceding_sample.append(sample)
    for m in log["motions"]:
        z = m["observation"]
        if not all(c["visible"] for c in z["cubes"].values()):
            continue
        red, green = (z["cubes"][c]["xyz"] for c in ("red", "green"))
        grip, call = z["gripper"]["xyz"], z["pending"]["tool"]
        apart = distance(red[:2], green[:2]) > .075
        near_green = distance(grip, green) <= .045 and distance(grip, red) > .075
        if call == "close_gripper" and green_cleared and apart and near_green:
            true = m["evaluation_xyz"]
            physical = distance(grip, true["green"]) <= .055 and distance(grip, true["red"]) > .065
            result.append(dict(index=m["index"], block=m["block"], physically_near_green=physical,
                               program_grasp_target=preceding_sample[m["index"]]))
        if call == "open_gripper" and apart and near_green:
            green_cleared = True
        if distance(red[:2], green[:2]) < .045:
            green_cleared = False
    return result


def main():
    rows = []
    probes = []
    for path in sorted(ROOT.glob("*.json")):
        log = json.loads(path.read_text())
        if not isinstance(log, dict) or not log.get("complete") or "motions" not in log:
            continue
        if log.get("first_block_only"):
            probes.append(dict(source=path.name, success=log["success"], evaluator_events=log["evaluator_events"],
                               alerts=[dict(step=log["motions"][a["index"]]["step"], **a) for a in candidates(log)]))
            continue
        alerts = candidates(log)
        from capx.utils.launch_utils import _parse_multi_turn_decision
        feedback = {}
        for g in log["generations"][1:]:
            bank = ROOT / "generations" / f"{g.get('bank_key', g['key'])}-{g['sha256']}.json"
            reply = json.loads(bank.read_text())["reply"]
            assert reply["id"] == g["response_id"]
            decision, _ = _parse_multi_turn_decision(reply["choices"][0]["message"]["content"])
            feedback[int(g["key"].rsplit("-", 1)[1])] = decision
        assert sum(d == "regenerate" for d in feedback.values()) == log["regenerations"]
        for alert in alerts:
            alert["next_feedback"] = feedback.get(alert["block"])
        green_checks = green_regrasp_check(log)
        for check in green_checks:
            check["next_feedback"] = feedback.get(check["block"])
            check["unfinished"] = not log["blocks"][check["block"]-1]["task_completed"]
        late = []
        for m in log["motions"]:
            z = m["observation"]
            if z["pending"]["tool"] != "home_pose" or z["previous_call"]["tool"] != "open_gripper":
                continue
            cubes = z["cubes"]
            if not all(p["visible"] for p in cubes.values()):
                continue
            gap = distance(cubes["red"]["xyz"][:2], cubes["green"]["xyz"][:2])
            if gap <= .04:
                continue
            b = log["blocks"][m["block"]-1]
            true = m["evaluation_xyz"]
            if (not b["task_completed"] and m["index"]+1 == b["first_motion"]+b["motion_count"]
                    and distance(true["red"][:2], true["green"][:2]) > .04):
                late.append(dict(index=m["index"], block=m["block"], camera_gap_m=gap,
                                 next_feedback=feedback.get(m["block"])))
        supported = [a for a in alerts if a["supported"] and a["unfinished"]]
        supported.extend(a for a in green_checks if a["physically_near_green"] and a["unfinished"]
                         and "red" in (a["program_grasp_target"] or "").lower())
        regenerate_blocks = sorted({a["block"] for a in supported if a["next_feedback"] == "regenerate"})
        first_regen = next((b for b, d in feedback.items() if d == "regenerate"), None)
        generation_s = sum(c["http_s"] for c in log["generations"])
        # Replay of a shared initial plan takes milliseconds. Charge its original latency.
        charged_wall_s = log["wall_s"] + sum(max(0, c["http_s"] - (c["end_s"]-c["begin_s"]))
                                              for c in log["generations"])
        if log.get("resumed_blocks"):
            archive = json.loads((ROOT / "interrupted" / path.name).read_text())
            for old, replayed in zip(archive["blocks"], log["blocks"]):
                charged_wall_s += (old["end_s"]-old["begin_s"]) - (replayed["end_s"]-replayed["begin_s"])
            for alert in alerts:
                if alert["block"] <= log["resumed_blocks"]:
                    end = archive["blocks"][alert["block"]-1]["end_s"]
                    alert["lead_s"] = end - archive["motions"][alert["index"]]["at_s"]
        rows.append(dict(case=log["case"], seed=log["seed"], success=log["success"],
                         regenerations=log["regenerations"], feedback=feedback, motions=len(log["motions"]),
                         initial_plan_s=log["generations"][0]["http_s"], generation_s=generation_s,
                         charged_wall_s=charged_wall_s, alerts=alerts, possible_wrong_cube=green_checks,
                         caught_before_first_regeneration=first_regen in regenerate_blocks,
                         warned_regenerated_blocks=regenerate_blocks,
                         post_release_home=late,
                         caught_before_incomplete_finish=any(a["next_feedback"] == "finish" for a in supported)))
    save(ROOT / "audit.json", rows)
    if probes:
        save(ROOT / "stress_audit.json", probes)
    for r in rows:
        print(r["case"], r["seed"], r["success"], r["regenerations"],
              [(x["index"], x["supported"], x["unfinished"]) for x in r["alerts"]])


if __name__ == "__main__":
    main()
