"""Reproduce the ordinary-stack Step 4 trace with previously timed Gemini code."""

import argparse
import json
from pathlib import Path

import numpy as np

from .trajectory import Plan, record_episode


BASELINE = Path("/workspace/cap-x/outputs")
RUN = "cube_disturbance_20261204T223752Z"
TRIAL = "trial_01_sandboxrc_0_reward_1.000_taskcompleted_1"


def main():
    from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel
    from capx.envs.tasks.base import CodeExecEnvConfig
    from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    responses = BASELINE / "google_gemini-3.1-pro-preview" / RUN / TRIAL / "all_responses.json"
    initial = json.loads(responses.read_text())[0]["code_blocks"][0]
    fast = json.loads(Path(__file__).with_name("live_results").joinpath("fast.json").read_text())
    robot = FrankaRobosuiteCubesLowLevel(privileged=True, enable_render=True)
    try:
        env = FrankaPickPlaceCodeEnv(CodeExecEnvConfig(robot, ["FrankaControlApi"]))
        robot.robosuite_env.rng.bit_generator.state = np.random.PCG64(1).state
        env.reset(seed=1)
        # Cached answers in this demonstration avoid new paid requests. The
        # initial latency is the first model query in the paired pilot log.
        trace = record_episode(
            env, lambda camera, grip: Plan(initial, str(responses) + " block 0", 41.07),
            lambda z: "continue" if z["pending"]["present"] else "fast",
            lambda effort, checkpoint, observation: Plan(fast["program"], fast["response_id"], fast["seconds"]),
            timeout_s=180, legacy_actions=True,
        )
        trace["configuration"] = {
            "condition": "ordinary stack", "purpose": "development walkthrough",
            "placement_rng": "PCG64(1) restored before reset", "reset_seed": 1,
            "api": "FrankaControlApi", "frame": "robot0_robotview", "timeout_s": 180,
            "grasp_sampling": "first request to Contact-GraspNet seeded with Python, NumPy and torch seed 1",
            "policy": "continue when a motion is pending; cached fast replacement on unfinished exit",
            "initial_model": "google/gemini-3.1-pro-preview", "temperature": 1.0, "max_tokens": 20480,
            "initial_effort": "pilot CLI medium; upstream client omitted field from Gemini request",
            "initial_time_source": str(BASELINE / "baseline_rerun_20261204T223752Z/cube_disturbance.log") + ":68",
            "capx_revision": "53e9966d7a8e2fa7494676772bccc35280f5c0ed",
            "robosuite_revision": "97292732ed909ac3ae116579fb768607034a4dbd",
        }
        args.output.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
        print(trace["status"], len(trace["decisions"]), trace["timing"]["by_category_ns"])
    finally:
        robot.robosuite_env.close()


if __name__ == "__main__":
    main()
