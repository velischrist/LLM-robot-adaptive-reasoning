"""Matched diagnostic of the target-recheck hint on three archived interruptions."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import binary_comparison as batch
from . import final_qmdp as study
from .gemini import GRASP_RECHECK, REACQUIRE_BRANCH, TARGET_RECHECK
from .opportunity_pilot import StudyBudget
from .pilot import digest, save

OUT = Path(__file__).with_name("target_recheck_results")
SEEDS = (801, 804, 805)
LIMIT = 18


def physics(low):
    env = low.robosuite_env
    positions = env.sim.data.body_xpos
    red = positions[env.cubeA_body_id]
    green = positions[env.cubeB_body_id]
    return dict(step=int(low._sim_step_count), stacked=bool(low.task_completed()),
                grasped=bool(env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cubeA)),
                red_green_xy_cm=float(100 * np.linalg.norm(red[:2] - green[:2])),
                red_height_over_table_cm=float(100 * (red[2] - env.table_offset[2])))


def archived_signature(body, grasp_check=None):
    old = deepcopy(body)
    hint = " " + TARGET_RECHECK + (" " + GRASP_RECHECK if grasp_check else "")
    if grasp_check == "branch":
        hint += " " + REACQUIRE_BRANCH
    count = 0
    for message in old["messages"]:
        if isinstance(message["content"], str):
            count += message["content"].count(hint)
            message["content"] = message["content"].replace(hint, "")
        else:
            for part in message["content"]:
                if part["type"] == "text":
                    count += part["text"].count(hint)
                    part["text"] = part["text"].replace(hint, "")
    assert count == 1
    return digest(old)


class MatchedArm(study.Arm):
    explain_interruption = True
    include_target_evidence = True
    grasp_check = None

    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        row["early_planner_prompt"] = {None: "target_recheck", "verify": "target_and_grasp_recheck",
                                       "branch": "explicit_reacquire"}[self.grasp_check]

    def decide(self, z, low, tape, counts, credit):
        self.low = low
        choice = super().decide(z, low, tape, counts, credit)
        self.motion_states.append(dict(tool=z["pending"]["tool"], choice=choice, **physics(low)))
        return choice


def run(seed, layout_limit, *, grasp_check=None):
    arm = {None: "recheck", "verify": "grasp-recheck", "branch": "explicit-reacquire"}[grasp_check]
    key = f"stale-{seed}-{arm}"
    if (OUT / f"{key}.json").exists():
        return
    original = study.read(study.completed("stale", seed, "refit"))
    (index,) = [i for i, d in enumerate(original["decisions"]) if d["choice"] == "replan"]
    early = next(t for t in original["turns"] if t["stage"] == "supervisor")
    fork = MatchedArm("stale", seed, arm, "continue")
    fork.grasp_check = grasp_check
    fork.output = OUT
    fork.public_policy = study.controller(index=index)
    fork.motion_states = []
    feedback = []
    old_transport = batch.transport
    old_planner = batch.replacement_planner

    def checked(name, url, **kwargs):
        if kwargs["directory"] == study.ROOT:
            return old_transport(name, url, **dict(kwargs, allow_submit=False, limit=0))
        assert kwargs["directory"] == OUT and name.startswith(key + "-turn-")
        body = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        signature = digest(body)
        if name == key + "-turn-1":
            assert fork.carries == original["carries"][:1]
            assert archived_signature(body, grasp_check) == early["request"]
        folder = OUT / "generations"
        if not (folder / f"{name}-{signature}.json").exists() and len(list(folder.glob(key + "-*.json"))) >= layout_limit:
            raise StudyBudget("Per-layout allocation reached")
        return old_transport(name, url, **dict(kwargs, limit=LIMIT))

    def planner(env, **kwargs):
        native = old_planner(env, **kwargs)
        def step(action, checkpoint, view):
            feedback.append(dict(trigger="automatic" if checkpoint.pending is None else "early",
                                 reason=checkpoint.exit_reason, **physics(fork.low)))
            save(OUT / f"{key}-physical.json", dict(motions=fork.motion_states, feedback=feedback))
            return native(action, checkpoint, view)
        return step

    with patch.object(batch, "transport", checked), patch.object(batch, "replacement_planner", planner):
        batch.episode("stale", seed, arm, LIMIT, archive=study.ROOT, fork=fork)
    save(OUT / f"{key}-physical.json", dict(motions=fork.motion_states, feedback=feedback))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("target", "grasp", "branch"), default="target")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    seeds, allocations, prompt = {
        "target": (SEEDS, (6, LIMIT), None),
        "grasp": ((801, 805), (1, 3, LIMIT), "verify"),
        "branch": ((801,), (1,), "branch"),
    }[stage]
    for layout_limit in allocations:
        for seed in seeds:
            try:
                run(seed, layout_limit, grasp_check=prompt)
            except StudyBudget as ex:
                print(seed, ex, flush=True)


if __name__ == "__main__":
    main()
