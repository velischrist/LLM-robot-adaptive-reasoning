"""Step 5 training-only matched checkpoint pilot. The local run never queries a model."""

import argparse
import hashlib
import json
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .checkpoint import physics_state, reset_stack_fixture
from .gemini import archived_action_messages, replacement_messages
from .hook import planner_observation, run_supervised
from .observation import ObservationHistory, cube_estimates, read_sensors


CASES = ("ordinary", "stale", "corrected", "missed")
TRAIN_SEEDS = (1, 2)
ARCHIVE = Path(__file__).with_name("live_results")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def task_config_path(case):
    import capx

    if case in ("stale", "corrected"):
        return Path(__file__).resolve().parents[1] / "cube_disturbance/disturbed_cube_stack_multiturn.yaml"
    task = {"ordinary": "cube_stack", "missed": "cube_restack"}[case]
    configs = Path(capx.__file__).resolve().parents[1] / "env_configs"
    return configs / task / f"franka_robosuite_{task}_multiturn_vf.yaml"


def environment(case, seed, *, archived_prompt=False):
    from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel
    from capx.envs.simulators.robosuite_cubes_restack import FrankaRobosuiteCubesRestackLowLevel
    from capx.envs.tasks.base import CodeExecEnvConfig
    from capx.envs.tasks.franka.franka_cube_restack import FrankaRestackCodeEnv
    from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv
    from experiments.cube_disturbance.disturbed_cube_stack import DisturbedCubeStack

    cls = FrankaPickPlaceCodeEnv
    options = dict(enable_render=True, privileged=True)
    if case == "missed":
        low = FrankaRobosuiteCubesRestackLowLevel(**options)
        cls = FrankaRestackCodeEnv
    elif case in ("stale", "corrected"):
        low = DisturbedCubeStack(disturbance_seed=seed-1, **options)
    else:
        low = FrankaRobosuiteCubesLowLevel(**options)
    cfg = CodeExecEnvConfig(low, ["FrankaControlApi"])
    if not archived_prompt:
        from capx.envs.configs.loader import DictLoader
        native = DictLoader.load(str(task_config_path(case)))["env"]["cfg"]
        cfg.prompt = native["prompt"]
        cfg.multi_turn_prompt = native["multi_turn_prompt"]
    env = cls(cfg)
    if not archived_prompt:
        env.supervisor_task_config = task_config_path(case)
    return env


def fixture_messages(env):
    """Rebuild the original task text only for the historical checkpoint fingerprint."""
    messages = deepcopy(env._full_prompt)
    content = messages[-1]["content"][0]
    assert content["text"].startswith(env._task_prompt)
    content["text"] = env.prompt + content["text"][len(env._task_prompt):]
    return messages


def setup(env, case, seed):
    start, _, height, program = reset_stack_fixture(env, seed)
    robot = env.low_level_env
    poses = robot.get_observation()["cube_poses"]
    green = poses["secondary"][:3].astype(float)
    if case == "corrected":
        # Remeasure with the program's public camera tool immediately before
        # placement. Preserve grasp orientation and the already computed height.
        statement = "    goto_pose(position, quat, z_approach=approach)"
        program = program.replace(statement, (
            '    if approach:\n        green_now = get_object_pose("green cube")[0]\n'
            '        position = [*green_now[:2], position[2]]\n' + statement))
    elif case == "missed":
        # Controlled negative example: the first grasp misses green by 9 cm.
        # The pending lateral transfer assumes the preceding lift carried it.
        pick = green + [0, 0.09, 0]
        aside = green + [0.09, 0, -height]
        red = poses["primary"][:3].astype(float)
        points = [pick, pick + [0, 0, .15], aside + [0, 0, .15], aside,
                  red, red + [0, 0, .15], aside + [0, 0, height]]
        program = f"""quat = [0., 0., 1., 0.]
points = {[p.tolist() for p in points]!r}
open_gripper()
goto_pose(points[0], quat, z_approach=0.1)
close_gripper()
goto_pose(points[1], quat)
goto_pose(points[2], quat)
goto_pose(points[3], quat, z_approach=0.1)
open_gripper()
goto_pose(points[4], quat, z_approach=0.1)
close_gripper()
goto_pose(points[5], quat)
goto_pose(points[6], quat, z_approach=0.1)
open_gripper()
"""
    return start, program, green


def simple_choice(z):
    """Provisional untuned pilot rule, using only Step 4 observations."""
    if z["pending"]["tool"] is None or z["previous_call_returned"] is False:
        return "fast"
    if z["pending"]["tool"] != "goto_pose" or not z["delta_valid"]["gripper"]:
        return "continue"
    if z["delta"]["gripper"][2] < .07:
        return "continue"
    if not all(z["delta_valid"][color] for color in ("red", "green")):
        return "continue"
    red_lift, green_lift = (z["delta"][c][2] for c in ("red", "green"))
    if max(red_lift, green_lift) < .03:
        return "fast"
    if red_lift > .07:
        offset = np.subtract(z["pending"]["xyz"][:2], z["cubes"]["green"]["xyz"][:2])
        if np.linalg.norm(offset) > .035:
            return "fast"
    return "continue"


class Unfinished(Exception):
    pass


class CallLimit(Exception):
    pass


def run_arm(env, case, seed, action, directory, planner, *, live_protocol=False,
            horizon_s=90, allow_followups=True, action_protocol=False, native_turn=False):
    """Repeat the program prefix, then verify both physics and pending Python."""
    start, program, initial_green = setup(env, case, seed)
    robot = env.low_level_env
    initial_red_z = robot.get_observation()["cube_poses"]["primary"][2] if native_turn else None
    memory = ObservationHistory()
    common = {}
    costs = []
    choice_time = end_time = None
    previous_choice = None
    credit = 0.
    first_exit_s = None
    followups = 0
    decision_view = {}

    def clock():
        return time.monotonic() + credit

    def decide(cp):
        nonlocal choice_time, previous_choice, first_exit_s, followups
        camera, grip = read_sensors(env)
        z = memory.build(cp, cube_estimates(camera), grip, time.monotonic(), previous_choice)
        if action_protocol:
            decision_view.update(rgb=camera["images"]["rgb"], gripper_xyz_wxyz_opening=grip,
                                 supervisor_observation=z)
        if cp.pending is None:
            if live_protocol and common and allow_followups:
                if first_exit_s is None:
                    first_exit_s = clock() - choice_time
                followups += 1
                previous_choice = "fast"  # Archived low/high pilot.
                return previous_choice
            raise Unfinished(cp.exit_reason)
        selected = "continue"
        if len(cp.history) == 4 and not common:
            if cp.pending.name != "goto_pose":
                raise ValueError("Expected the placement or transfer call")
            poses = robot.get_observation()["cube_poses"]
            if native_turn and case == "stale" and poses["primary"][2] - initial_red_z < 0.1:
                raise ValueError("Shifted-placement fixture did not lift red")
            green = poses["secondary"][:3].astype(float)
            err = float(np.linalg.norm(cp.pending.arguments["position"][:2] - green[:2]))
            green_rise = float(green[2] - initial_green[2])
            if case == "missed":
                red = poses["primary"][:3]
                if abs(green_rise) > .02 or green[2] <= red[2] + .02:
                    raise ValueError("Restacking fixture did not produce the prescribed miss")
            elif (case == "stale" and err < .045) or (case != "stale" and err > .03):
                raise ValueError(f"{case}: unexpected pending XY error {err}")
            msgs = replacement_messages(fixture_messages(env), cp, planner_observation(env))
            common.update(start=start, state=physics_state(robot), checkpoint=asdict(cp),
                          step=robot._sim_step_count, prompt_hash=digest(msgs))
            path = directory / f"{case}-{seed}.json"
            if path.exists():
                saved = json.loads(path.read_text())["match"]
                restored = json.loads(json.dumps(common))
                if saved != restored:
                    different = [key for key in saved if saved[key] != restored.get(key)]
                    raise RuntimeError(f"Unmatched checkpoint {path}: {different}")
            elif action_protocol and not native_turn:
                raise FileNotFoundError(f"Missing saved checkpoint: {path}")
            else:
                save(path, dict(match=common, observation=z, rule_choice=simple_choice(z),
                                evaluation=dict(target_xy_error_m=err, green_rise_m=green_rise)))
            selected = simple_choice(z) if action == "rule" else action
            choice_time = time.monotonic()
        previous_choice = selected
        return selected

    def replan(request, cp, view):
        nonlocal credit, followups, first_exit_s
        if cp.pending is None and action_protocol:
            if not live_protocol or not common:
                raise Unfinished(cp.exit_reason)
            if first_exit_s is None:
                first_exit_s = clock() - choice_time
            followups += 1
        if native_turn:
            code, cached_s, response_id = planner(request, cp, view)
        else:
            messages = (archived_action_messages(env, request, cp, view) if action_protocol
                        else replacement_messages(env._full_prompt, cp, view))
            if not live_protocol and digest(messages) != common["prompt_hash"]:
                raise RuntimeError("Planner received a different checkpoint")
            code, cached_s, response_id = planner(request, messages, common)
        costs.append((cached_s, response_id))
        credit += cached_s
        return code

    def terminal(_):
        nonlocal end_time
        end_time = time.monotonic()

    try:
        def clock_with_horizon():
            if not live_protocol:
                return clock()
            # Start the intervention clock after reconstructing the shared prefix.
            return 0. if choice_time is None else clock() - choice_time

        def observe(e):
            if action_protocol:
                return decision_view
            if not live_protocol:
                return planner_observation(e)
            camera, gripper = read_sensors(e)
            return {"rgb": camera["images"]["rgb"], "gripper_xyz_wxyz_opening": gripper}

        outcome = run_supervised(env, program, decide, replan, on_terminal=terminal,
                                 observe=observe, clock=clock_with_horizon,
                                 timeout_s=horizon_s if live_protocol else 1000,
                                 legacy_actions=not action_protocol, native_feedback=native_turn,
                                 stop_at_program_exit=not allow_followups)
    except Unfinished as exc:
        end_time, outcome = time.monotonic(), str(exc)
    except CallLimit:
        end_time, outcome = time.monotonic(), "budget_censored"
    if choice_time is None:
        raise RuntimeError("Program never reached requested checkpoint")
    return dict(case=case, seed=seed, action=action, status=outcome,
                success=outcome == "success", remaining_s=end_time-choice_time+sum(s for s, _ in costs),
                response_ids=[rid for _, rid in costs], state=common["state"],
                first_exit_s=first_exit_s, followup_requests=followups)


def archived(effort, messages, common):
    action = {"low": "fast", "high": "deep"}[effort]
    answer = json.loads((ARCHIVE / f"{action}.json").read_text())
    if (answer["messages_sha256"] != digest(messages) or answer["initial_state"] != common["start"]
            or answer["handoff"]["state"] != common["state"]):
        raise RuntimeError("Archived answer belongs to a different checkpoint")
    return answer["program"], answer["seconds"], answer["response_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int, choices=TRAIN_SEEDS)
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(exist_ok=True, parents=True)
    for seed in (args.seed,) if args.seed is not None else TRAIN_SEEDS:
        for case in (args.case,) if args.case is not None else CASES:
            env = environment(case, seed, archived_prompt=True)
            try:
                actions = ["continue"]
                if seed == 1 and case == "stale":
                    actions = ["continue", "fast", "deep"]
                rows = []
                for repeat in range(3):
                    offset = repeat % len(actions)
                    for action in actions[offset:] + actions[:offset]:
                        row = run_arm(env, case, seed, action, directory, archived)
                        rows.append(dict(repeat=repeat, **row))
                        print(case, seed, repeat, action, row["status"], flush=True)
                    save(directory / f"{case}-{seed}-local.json", rows)
            finally:
                env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    main()
