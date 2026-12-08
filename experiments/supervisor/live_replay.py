"""Generate or replay a single Gemini answer at the Step 3 placement checkpoint."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .checkpoint import physics_state, reset_stack_fixture, traced
from .gemini import generate, replacement_messages, request_body
from .hook import EFFORT, MOTIONS, run_supervised


class StopReplay(Exception):
    """The one replacement for this trial was generated or has finished."""


def trial(env, action, phase, directory):
    robot = env.low_level_env
    api = env._apis["FrankaControlApi"]
    start, target, _, program = reset_stack_fixture(env)
    sim = robot.robosuite_env.sim
    red_id = robot.robosuite_env.cubeA_body_id
    initial_red_z = float(sim.data.body_xpos[red_id, 2])
    calls, decisions = [], []
    handoff = {}
    evaluation = {}
    source = directory / f"{action}.json"
    saved = json.loads(source.read_text()) if source.exists() else None
    if phase == "replay" and saved is None:
        raise FileNotFoundError(source)
    if saved is not None and "program" not in saved:
        raise RuntimeError(f"Unresolved prior request in {source}. Check its status before retrying.")

    def decide(checkpoint):
        if checkpoint.pending is None:
            raise StopReplay(checkpoint.exit_reason)
        choice = "continue"
        pending = checkpoint.pending
        if (not handoff and pending.name == "goto_pose"
                and np.array_equal(pending.arguments["position"], target)):
            choice = action
            handoff.update(step=robot._sim_step_count, state=physics_state(robot),
                           call_index=len(calls), cancelled_call=asdict(pending))
        decisions.append({"before_dispatch": len(calls), "call": pending.name, "choice": choice})
        return choice

    def replan(effort, checkpoint, observation):
        if effort != EFFORT[action] or physics_state(robot) != handoff["state"]:
            raise RuntimeError("Planner handoff mismatch")
        messages = replacement_messages(env._full_prompt, checkpoint, observation)
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        settings = request_body(messages, effort)
        del settings["messages"]
        common = dict(initial_state=start, handoff=handoff, messages_sha256=prompt_hash)
        if saved is not None:
            if saved["settings"] != settings or any(saved[k] != v for k, v in common.items()):
                raise RuntimeError("Checkpoint or settings differ from saved generation")
        if phase == "generate":
            # Compare before spending the second call, including exact PNG bytes.
            if action == "deep":
                first = json.loads((directory / "fast.json").read_text())
                if any(first[k] != v for k, v in common.items()):
                    raise RuntimeError("Fast/deep inputs differ")
            if saved is not None:
                raise StopReplay("using saved generation")
            record = dict(**common, settings=settings)
            # Reserve the call before submission. A timeout can still be billable.
            with source.open("x") as output:
                json.dump(dict(**record, status="request started"), output, indent=2)
            result = generate(messages, effort)
            temporary = source.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(**record, **asdict(result)), indent=2) + "\n")
            temporary.replace(source)
            raise StopReplay("generation saved")
        # Evaluator only. Save this after checking the exact model input.
        evaluation["green_xyz_at_handoff"] = (
            robot.get_observation()["cube_poses"]["secondary"][:3].tolist()
        )
        evaluation["red_lift_at_handoff_m"] = float(sim.data.body_xpos[red_id, 2]) - initial_red_z
        return saved["program"]

    with ExitStack() as taps:
        for name in MOTIONS:
            taps.enter_context(patch.object(api, name, traced(robot, name, getattr(api, name), calls)))
        try:
            outcome = run_supervised(env, program, decide, replan, legacy_actions=True)
        except StopReplay as stop:
            outcome = str(stop)
    if not handoff:
        raise RuntimeError("Trial did not reach the stale placement")
    if phase == "replay":
        after = calls[handoff["call_index"]:]
        first = after[0] if after else None
        if first and first["state"] != handoff["state"]:
            raise RuntimeError("Robot moved before first replacement motion")
        result = dict(outcome=outcome, success=bool(robot.task_completed()),
                      replacement_calls=after, decisions=decisions,
                      disturbance=robot.disturbance_events, evaluation=evaluation)
        (directory / f"{action}_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{action} {phase}: {outcome}", flush=True)


def main():
    from capx.envs.tasks.base import CodeExecEnvConfig
    from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv
    from experiments.cube_disturbance.disturbed_cube_stack import DisturbedCubeStack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["generate", "replay"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    robot = DisturbedCubeStack(privileged=True, enable_render=True)
    try:
        env = FrankaPickPlaceCodeEnv(CodeExecEnvConfig(robot, ["FrankaControlApi"]))
        for action in ("fast", "deep"):
            trial(env, action, args.phase, args.directory)
    finally:
        robot.robosuite_env.close()


if __name__ == "__main__":
    main()
