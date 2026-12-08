"""Full-policy comparison from a shared medium-effort plan on a moved-target train layout."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import yaml

from .gemini import replacement_messages
from .observation import cube_estimates, read_sensors
from .pilot import CallLimit, digest, environment, physics_state, save, simple_choice
from .pilot_live import Bank, check_program
from .trajectory import Plan, record_episode


HORIZON = 90
POLICIES = ("native", "continue", "rule", "script", "fast", "deep", "alternating")


def reset(env):
    env.low_level_env.robosuite_env.rng.bit_generator.state = np.random.PCG64(1).state
    env._apis["FrankaControlApi"].cfg = None
    env.reset(seed=1)
    env.low_level_env.robosuite_env._get_observations(force_update=True)
    return physics_state(env.low_level_env)


@contextmanager
def shared_grasp(env, path):
    """Pair a stochastic grasp sample at an identical physical state and charge its latency."""
    cache = json.loads(path.read_text()) if path.exists() else {}
    api = env._apis["FrankaControlApi"]
    original = api.sample_grasp_pose
    @wraps(original)
    def grasp(object_name):
        key = digest([physics_state(env.low_level_env), object_name])
        if key in cache:
            time.sleep(cache[key]["seconds"])
            return tuple(np.asarray(x) for x in cache[key]["result"])
        start = time.monotonic()
        answer = original(object_name)
        cache[key] = dict(seconds=time.monotonic()-start, result=[x.tolist() for x in answer])
        save(path, cache)
        return answer
    with patch.object(api, "sample_grasp_pose", grasp):
        yield


def panel(env, name, initial, bank, directory):
    from capx.utils.launch_utils import (_build_multi_turn_decision_prompt_legacy,
        _extract_code, _get_visual_feedback, _parse_multi_turn_decision)
    ids, choices = [], []
    def query(messages, effort, raw=False):
        key = f"baseline-{effort}-{digest(messages)[:24]}"
        cached = (bank.directory / f"{key}.json").exists()
        answer = bank.get(key, messages, effort, submit=True, raw=raw)
        ids.append(answer["response_id"])
        return Plan(answer["program"], answer["response_id"], answer["seconds"] if cached else 0)

    start = time.monotonic()
    extra = initial.cached_generation_s
    if name == "native":
        template = yaml.safe_load(Path("/workspace/cap-x/env_configs/cube_stack/"
            "franka_robosuite_cube_stack_multiturn_vf.yaml").read_text())["env"]["cfg"]["multi_turn_prompt"]
        read_sensors(env)
        code = initial.program
        blocks = []
        while time.monotonic()-start+extra < HORIZON:
            check_program(code)
            obs, _, _, truncated, info = env.step(code)
            blocks.append(code)
            if env.low_level_env.task_completed():
                outcome = "success"
                break
            if truncated:
                outcome = "timeout"
                break
            prompt = template.format(executed_code="\n".join(blocks),
                                     console_stdout=info["stdout"], console_stderr=info["stderr"])
            messages = _build_multi_turn_decision_prompt_legacy(obs, prompt, _get_visual_feedback(env)[0])
            plan = query(messages, "medium", raw=True)
            extra += plan.cached_generation_s
            decision, raw = _parse_multi_turn_decision(plan.program)
            if decision == "finish":
                outcome = "native_finish_unfinished"
                break
            code = "\n".join(_extract_code(raw))
        else:
            outcome = "timeout"
        total = time.monotonic()-start+extra
    else:
        def policy(z):
            if name in ("script", "continue"):
                choice = "continue" if z["pending"]["present"] else "fast"
            elif name == "rule":
                choice = simple_choice(z)
                if choice == "fast" and z["previous_choice"] in ("fast", "deep") and (
                        z["previous_call_returned"] is False or not z["pending"]["present"]):
                    choice = "deep"
            elif name == "alternating":
                choice = ("fast", "deep")[len(choices)%2]
            else:
                choice = name
            choices.append(choice)
            return choice

        def replan(effort, cp, view):
            plan = query(replacement_messages(env._full_prompt, cp, view), effort)
            check_program(plan.program)
            return plan

        api = env._apis["FrankaControlApi"]
        move = api.goto_pose
        sense = api.get_object_pose
        previous_green = None
        corrected = False
        @wraps(sense)
        def track(object_name, *args, **kwargs):
            nonlocal previous_green
            result = sense(object_name, *args, **kwargs)
            if "green" in object_name.lower():
                previous_green = np.asarray(result[0]).copy()
            return result
        @wraps(move)
        def correct(position, quaternion_wxyz, z_approach=0.0):
            nonlocal corrected
            if not corrected and previous_green is not None:
                camera, grip = read_sensors(env)
                cubes = cube_estimates(camera)
                red = cubes["red"]
                if (red is not None and grip[2]-position[2] > .06
                        and np.linalg.norm(grip[:3] - red) < .06
                        and np.linalg.norm(np.asarray(position)[:2] - previous_green[:2]) < .045):
                    latest = sense("green cube")[0]
                    position = np.array(position, dtype=float)
                    position[:2] += latest[:2] - previous_green[:2]
                    corrected = True
            return move(position, quaternion_wxyz, z_approach=z_approach)
        from contextlib import ExitStack
        with ExitStack() as taps:
            if name == "script":
                taps.enter_context(patch.object(api, "get_object_pose", track))
                taps.enter_context(patch.object(api, "goto_pose", correct))
            trace = record_episode(env, lambda *_: initial, policy, replan, timeout_s=HORIZON,
                                   legacy_actions=True)
        outcome = trace["status"]
        total = trace["timing"]["total_ns"]/1e9
    row = dict(policy=name, status=outcome, total_s=total, success=outcome=="success",
               initial_id=initial.source, other_ids=ids, choices=choices)
    if name == "script":
        row["remeasured_before_placement"] = corrected
    return row


def main():
    from capx.utils.launch_utils import _get_visual_feedback
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    bank = Bank(args.directory, args.limit)
    path = args.directory / "live-policy-panel.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    env = environment("stale", 1, archived_prompt=True)
    try:
        state = reset(env)
        messages = deepcopy(env._full_prompt)
        messages[-1]["content"].append({"type":"image_url","image_url":{"url":_get_visual_feedback(env)[0]}})
        answer = bank.get("baseline-initial", messages, "medium", submit=True)
        initial = Plan(answer["program"], answer["response_id"], answer["seconds"])
        check_program(initial.program)
        for name in POLICIES:
            if any(row["policy"] == name for row in rows):
                continue
            if reset(env) != state:
                raise RuntimeError("Baseline initial state mismatch")
            try:
                with shared_grasp(env, args.directory / "panel-grasps.json"):
                    row = panel(env, name, initial, bank, args.directory)
            except CallLimit:
                row = dict(policy=name, status="budget_censored", initial_id=initial.source)
            rows.append(dict(start=state, **row))
            save(path, rows)
            print(name, row["status"], row.get("total_s"), flush=True)
    finally:
        env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    main()
