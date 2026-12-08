"""Step 3 mechanical replay with real Franka controls and deterministic programs."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .hook import MOTIONS, resolved_call, run_supervised


def physics_state(robot):
    sim = robot.robosuite_env.sim
    state = np.r_[sim.data.time, sim.data.qpos, sim.data.qvel, sim.data.qacc_warmstart,
                  sim.data.ctrl, robot._current_joints, robot._gripper_fraction]
    return hashlib.sha256(state.tobytes()).hexdigest()


def stack_program(pick, target):
    # Two distinct loop iterations after the grasp. Include the cached target
    # literally so the stale branch cannot silently acquire a new measurement.
    lift = pick + [0, 0, 0.20]
    return f"""quat = [0., 0., 1., 0.]
open_gripper()
goto_pose({pick.tolist()!r}, quat, z_approach=0.1)
close_gripper()
for position, approach in [({lift.tolist()!r}, 0.0), ({target.tolist()!r}, 0.1)]:
    goto_pose(position, quat, z_approach=approach)
open_gripper()
"""


def traced(robot, name, function, trace):
    @wraps(function)
    def invoke(*args, **kwargs):
        call = resolved_call(name, function, args, kwargs)
        trace.append(dict(**asdict(call), state=physics_state(robot),
                          step=robot._sim_step_count))
        return function(*args, **kwargs)
    return invoke


def reset_stack_fixture(env, seed=1):
    robot = env.low_level_env
    api = env._apis["FrankaControlApi"]
    # Restore the upstream sampler's RNG at reset for this one fixture. Verify
    # the resulting settled physical state independently of the trial ID.
    robot.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
    api.cfg = None  # reset the public motion tool's previous IK solution
    env.reset(seed=seed)
    robot.robosuite_env._get_observations(force_update=True)
    obs = robot.get_observation()
    start = physics_state(robot)
    pick = obs["cube_poses"]["primary"][:3].astype(float)
    target = obs["cube_poses"]["secondary"][:3].astype(float)
    stack_height = robot.robosuite_env.cubeA.size[2] + robot.robosuite_env.cubeB.size[2]
    target[2] += stack_height
    program = stack_program(pick, target)
    return start, target, stack_height, program


def replay(env, mode):
    robot = env.low_level_env
    api = env._apis["FrankaControlApi"]
    start, target, stack_height, program = reset_stack_fixture(env)
    decisions, trace = [], []
    handoff = {}

    def decide(checkpoint):
        call = checkpoint.pending
        if call is None:
            raise AssertionError(f"{mode} did not stack: {checkpoint.exit_reason}, {trace}")
        choice = "continue"
        if (mode == "interrupt" and call.name == "goto_pose"
                and np.array_equal(call.arguments["position"], target)):
            choice = "fast"
            handoff.update(old=asdict(call), state=physics_state(robot), index=len(trace))
        decisions.append([call.name, choice])
        return choice

    def replacement(effort, checkpoint, observation):
        assert effort == "low" and checkpoint.pending is not None
        assert observation["rgb"].shape[-1] == 3
        assert observation["gripper_xyz_wxyz_opening"].shape == (8,)
        assert robot.disturbance_events[-1]["status"] == "applied"
        assert physics_state(robot) == handoff["state"]
        xyz = robot.get_observation()["cube_poses"]["secondary"][:3].astype(float)
        xyz[2] += stack_height
        handoff["new_position"] = xyz.tolist()
        return f"goto_pose({xyz.tolist()!r}, [0., 0., 1., 0.], z_approach=0.1)\nopen_gripper()"

    with ExitStack() as taps:
        for name in MOTIONS:
            fn = getattr(api, name)
            taps.enter_context(patch.object(api, name, traced(robot, name, fn, trace)))
        if mode == "native":
            _, _, _, _, info = env.step(program)
            assert info["sandbox_rc"] == 0, info["stderr"]
        else:
            outcome = run_supervised(env, program, decide, replacement, legacy_actions=True)
            assert outcome == "success", outcome
    assert robot.task_completed(), f"{mode}: no released stack; calls={trace}"
    if mode == "interrupt":
        first = trace[handoff["index"]]
        assert first["state"] == handoff["state"] and first["name"] == "goto_pose"
        assert first["arguments"]["position"] == handoff["new_position"]
        assert all(row["arguments"] != handoff["old"]["arguments"] for row in trace)
        assert np.isclose(np.linalg.norm(target[:2] - np.array(handoff["new_position"][:2])),
                          0.06, atol=1e-4)
        assert decisions[-1] == ["open_gripper", "continue"]
    return dict(start=start, finish=physics_state(robot), success=True, calls=trace,
                decisions=decisions, handoff=handoff,
                disturbance=getattr(robot, "disturbance_events", []))


def main():
    if not __debug__:
        raise RuntimeError("Run the checkpoint with Python assertions enabled.")
    from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel
    from capx.envs.tasks.base import CodeExecEnvConfig
    from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv
    from experiments.cube_disturbance.disturbed_cube_stack import DisturbedCubeStack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    results = {}
    for cls, modes in [(FrankaRobosuiteCubesLowLevel, ["native", "continue"]),
                       (DisturbedCubeStack, ["interrupt"])]:
        robot = cls(privileged=True, enable_render=cls is DisturbedCubeStack)
        try:
            env = FrankaPickPlaceCodeEnv(CodeExecEnvConfig(robot, ["FrankaControlApi"]))
            for mode in modes:
                results[mode] = replay(env, mode)
        finally:
            robot.robosuite_env.close()
    native, hooked = results["native"], results["continue"]
    for field in ("start", "finish", "calls", "success"):
        assert native[field] == hooked[field], f"Replay mismatch: {field}"
    assert [row["name"] for row in native["calls"]] == [
        "open_gripper", "goto_pose", "close_gripper", "goto_pose", "goto_pose", "open_gripper"]
    assert hooked["decisions"] == [[row["name"], "continue"] for row in native["calls"]]
    print(json.dumps(results, indent=2))
    if args.trace:
        args.trace.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
