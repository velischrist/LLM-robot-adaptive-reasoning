"""Paired ordinary/moved training baselines using the Step 4 Gemini initial plan."""

import argparse
import json
import time
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .observation import read_sensors
from .pilot import TRAIN_SEEDS, environment, physics_state, save, simple_choice
from .trajectory import Plan, record_episode


class NeedsGeneration(Exception):
    pass


@contextmanager
def shared_perception(env, prefix):
    """Pair the three perception answers before the first motion, plus their cost."""
    api = env._apis["FrankaControlApi"]
    stats = {"used": 0, "cached_s": 0.0}

    def wrap(tool, function):
        @wraps(function)
        def invoke(*args, **kwargs):
            i = stats["used"]
            if i >= 3:
                return function(*args, **kwargs)
            signature = [tool, list(args), kwargs, physics_state(env.low_level_env)]
            if i == len(prefix):
                before = time.monotonic()
                result = function(*args, **kwargs)
                prefix.append((signature, deepcopy(result), time.monotonic() - before))
            else:
                key, result, elapsed = prefix[i]
                if key != signature:
                    raise RuntimeError("Initial perception call or physical state differs")
                stats["cached_s"] += elapsed
            stats["used"] += 1
            return deepcopy(result)
        return invoke

    with ExitStack() as taps:
        for tool in ("get_object_pose", "sample_grasp_pose"):
            taps.enter_context(patch.object(api, tool, wrap(tool, getattr(api, tool))))
        yield stats


def baseline(env, name, initial):
    robot = env.low_level_env
    code = initial.program
    if name == "script":
        anchor = "place_obj_pos = green_pos.copy()"
        if code.count(anchor) != 1:
            raise ValueError("Initial program's placement calculation changed")
        code = code.replace(anchor, 'green_pos, _, green_bbox = get_object_pose("green cube", '
                            'return_bbox_extent=True)\n' + anchor)

    calls = []
    def policy(z):
        if name == "rule":
            choice = simple_choice(z)
            if choice == "fast" and z["previous_choice"] in ("fast", "deep") and (
                    z["previous_call_returned"] is False or not z["pending"]["present"]):
                choice = "deep"
        elif name == "alternating":
            choice = ("fast", "deep")[len(calls) % 2]
        elif name in ("fast", "deep"):
            choice = name
        else:
            choice = "continue" if z["pending"]["present"] else "fast"
        calls.append(choice)
        return choice

    def no_new_query(effort, cp, view):
        raise NeedsGeneration(effort)

    start = time.monotonic()
    if name == "native":
        read_sensors(env)
        _, _, _, _, info = env.step(code)
        status = "success" if robot.task_completed() else "needs_native_feedback"
        return dict(status=status, native_rc=info["sandbox_rc"],
                    observed_s=time.monotonic()-start + initial.cached_generation_s)
    try:
        trace = record_episode(env, lambda *_: Plan(code, initial.source, initial.cached_generation_s),
                               policy, no_new_query, timeout_s=180, legacy_actions=True)
    except NeedsGeneration as exc:
        return dict(status="needs_generation", effort=str(exc), choices=calls,
                    observed_s=time.monotonic()-start + initial.cached_generation_s)
    return dict(status=trace["status"], observed_s=trace["timing"]["total_ns"]/1e9, choices=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    recorded = json.loads(Path(__file__).with_name("step4_trace.json").read_text())["plans"][0]
    initial = Plan(recorded["program"], recorded["source"], recorded["cached_generation_s"])
    policies = ["native", "continue", "rule", "script", "fast", "deep", "alternating"]
    for seed in TRAIN_SEEDS:
        for case in ("ordinary", "stale"):
            env = environment(case, seed, archived_prompt=True)
            rows = []
            try:
                # The initial Gemini code's perception and grasp sample precede
                # its first motion. Reuse those three sensor results across
                # policies on this layout, charging their measured latencies.
                prefix = []
                reference = None
                for name in policies:
                    robot = env.low_level_env
                    robot.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
                    api = env._apis["FrankaControlApi"]
                    api.cfg = None
                    env.reset(seed=seed)
                    robot.robosuite_env._get_observations(force_update=True)
                    start_state = physics_state(robot)
                    if reference is not None and reference != start_state:
                        raise RuntimeError("Baseline initial states differ")
                    reference = start_state
                    with shared_perception(env, prefix) as stats:
                        row = baseline(env, name, initial)
                    if stats["used"] != 3:
                        raise RuntimeError("Expected the three shared starting perception calls")
                    row["observed_s"] += stats["cached_s"]
                    rows.append(dict(policy=name, seed=seed, case=case, start=start_state,
                                     cached_perception_s=stats["cached_s"], **row))
                    print(case, seed, name, row["status"], flush=True)
                    save(args.directory / f"baselines-{case}-{seed}.json", rows)
            finally:
                env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    main()
