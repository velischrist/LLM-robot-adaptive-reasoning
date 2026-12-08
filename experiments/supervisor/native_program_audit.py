"""Audit the archived native stacking programs and print the shifted transport panel."""

import json
from hashlib import sha256
from math import dist
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def reply(directory, key, request, response_id):
    record = read(directory / "generations" / f"{key}-{request}.json")
    assert record["key"] == key and record["sha256"] == request
    assert record["reply"]["id"] == response_id
    return record["reply"]["choices"][0]["message"]["content"]


def check_code(content, program):
    # The archived responses contain plain Python or one fenced Python block.
    if "```python\n" in content:
        _, content = content.split("```python\n", 1)
        content, suffix = content.rsplit("```", 1)
        assert not suffix.strip()
    assert content.strip() == program.strip()


def audit_reused_program():
    origin = ROOT / "opportunity_results"
    parent = read(origin / "stale-8.json")
    turn = parent["generations"][0]
    content = reply(origin, turn["key"], turn["sha256"], turn["response_id"])
    code = parent["blocks"][0]["code"]
    check_code(content, code)
    directory = ROOT / "early_placement_results"
    decisions = []
    for row in read(directory / "summary.json")["rows"]:
        if row["action"] not in ("continue", "replan"):
            continue
        episode = read(directory / row["report"])
        plans = episode["trace"]["plans"]
        assert plans[0]["source"] == turn["response_id"] and plans[0]["program"] == code
        turns = episode["tape"]["turns"]
        assert len(turns) == len(plans) - 1
        for feedback, plan in zip(turns, plans[1:]):
            content = reply(directory, feedback["key"], feedback["request"], feedback["id"])
            if plan["program"]:
                check_code(content, plan["program"])
        decisions.append((row["case"], row["seed"], row["action"]))
    assert len(set(decisions)) == 12
    print(f"Verified the layout-8 source program and feedback records in {len(decisions)} branches.")


def audit_fresh_programs():
    directory = ROOT / "binary_results"
    hashes = set()
    print("Seed  red/hand XY cm  projected miss cm  rule decision  native endpoint")
    for seed in range(34, 40):
        native = read(directory / f"stale-{seed}-native.json")
        turn = native["turns"][0]
        code = native["initial_program"]
        check_code(reply(directory, turn["key"], turn["request"], turn["id"]), code)
        hashes.add(sha256(code.encode()).hexdigest())
        for case in ("ordinary", "stale"):
            for arm in ("native", "rule"):
                episode = read(directory / f"{case}-{seed}-{arm}.json")
                assert episode["initial_program"] == code and episode["initial_id"] == turn["id"]
                assert episode["turns"][0] == turn
        episode = read(directory / f"stale-{seed}-rule.json")
        for decision in episode["decisions"]:
            z = decision["observation"]
            if z["pending"]["tool"] == "goto_pose" and z["previous_call"]["tool"] == "close_gripper":
                break
            assert decision["choice"] == "continue"
        else:
            raise ValueError(f"No post-close transport found for seed {seed}")
        assert z["gripper"]["valid"] and all(c["visible"] for c in z["cubes"].values())
        hand = z["gripper"]["xyz"]
        red, green = (z["cubes"][c]["xyz"] for c in ("red", "green"))
        target = z["pending"]["xyz"]
        projected = [red[i] + target[i] - hand[i] for i in (0, 1)]
        print(f"{seed:4} {100*dist(red[:2], hand[:2]):15.1f} {100*dist(projected, green[:2]):17.1f}"
              f" {decision['choice']:>14}  {'stacked' if native['success'] else 'failed'}")
    assert len(hashes) == 6
    print(f"Verified {len(hashes)} distinct initial programs across 24 episode records.")


if __name__ == "__main__":
    audit_reused_program()
    audit_fresh_programs()
