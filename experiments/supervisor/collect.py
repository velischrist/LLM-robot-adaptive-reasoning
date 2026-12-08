"""Small Step 6 batch. Run from the CaP-X environment with the local services up."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from functools import wraps
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from .checkpoint import physics_state
from .gemini import replacement_planner
from .hook import resolved_call
from .opportunity_pilot import replay_perception, signals, transport
from .pilot import environment, save, task_config_path
from .pilot_live import check_program
from .trajectory import Plan, record_episode


OUT = Path(__file__).with_name("collection_results")
SEEDS = (10, 11, 12)
CASES = ("ordinary", "stale", "missed")
POLICIES = ("continue", "rule", "explore")
ACTIONS = ("continue", "quick_fix", "replan")


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def collect(case, seed, policy, limit, fork=None, *, output=OUT, parent_directory=None, repeat=None,
            after_fork=None, fixed_initial=None, inspect_decision=None):
    """Fork (decision index, action) reuses the parent through the pre-motion state.

    after_fork names the collection policy for decisions after the fork (default: policy).
    """
    from capx.envs.launch import LaunchArgs
    from capx.envs.trial import _capture_initial_visual_feedback, _query_initial_code
    from capx.utils.launch_utils import _extract_code, _load_config

    key = f"{case}-{seed}-{policy}"
    parent_directory = output if parent_directory is None else parent_directory
    parent = read(parent_directory / (key + ".json"), None) if fork else None
    if fork:
        key += f"-d{fork[0]}-{fork[1]}"
        if after_fork:
            key += f"-then-{after_fork}"
        if repeat is not None:
            key += f"-r{repeat}"
    dest = output / (key + ".json")
    if dest.exists():
        return
    output.mkdir(exist_ok=True, parents=True)
    tape_path = output / (key + "-tape.json")
    tape = read(tape_path, dict(perception=[], decisions=[], turns=[], prompt_version=2))
    source = parent["tape"] if fork else tape
    counts = dict(perception=0, decisions=0, turns=0)
    rng = np.random.default_rng(seed * 100 + CASES.index(case))
    close = None
    repairs = 0
    before_fork = bool(fork)
    chose_close = False

    def lookup(kind):
        data = source if before_fork else tape
        i = counts[kind]
        return data[kind][i] if i < len(data[kind]) else None

    def append(kind, value):
        i = counts[kind]
        counts[kind] += 1
        if i == len(tape[kind]):
            tape[kind].append(value)
            save(tape_path, tape)
        elif tape[kind][i] != value:
            raise RuntimeError(f"Replay mismatch at {kind} {i}")

    with ExitStack() as context:
        temp = context.enter_context(TemporaryDirectory())
        env = environment(case, seed)
        low, api = env.low_level_env, env._apis["FrankaControlApi"]
        context.callback(low.robosuite_env.close)
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
        api.cfg = None
        obs, _ = env.reset(seed=seed, options={"trial":seed})
        # Native CaP-X appends its initial image to a private copy. Later
        # observations continue to reference the clean environment task prompt.
        obs["full_prompt"] = deepcopy(obs["full_prompt"])
        start = physics_state(low)
        if parent:
            assert start == parent["start"]
        args = LaunchArgs(config_path=str(task_config_path(case)), output_dir=temp, record_video=False)
        _, config, _ = _load_config(args)
        config["output_dir"] = temp
        planner = replacement_planner(env)

        def queried(key_hint, fn):
            previous = lookup("turns")
            credit = 0.
            def send(url, **kwargs):
                nonlocal credit
                key_used = previous["key"] if previous else key_hint
                directory = parent_directory if before_fork else output
                response, item = transport(key_used, url, directory=directory, limit=limit,
                                           allow_submit=previous is None and not before_fork, **kwargs)
                row = dict(key=key_used, request=item["sha256"], id=item["reply"]["id"], http_s=item["seconds"])
                if previous:
                    assert previous == row
                # A shared initial request or an archived prefix keeps the original inference charge.
                if previous or (output / "generations" / f"{key_used}-{item['sha256']}.json") in cached_at_start:
                    credit = item["seconds"]
                append("turns", row)
                return response
            with patch("requests.post", side_effect=send):
                answer = fn()
            if answer.program is not None:
                check_program(answer.program)
            return replace(answer, cached_generation_s=credit)

        cached_at_start = set((output / "generations").glob("*.json"))
        def initial(*_):
            if fixed_initial is not None:
                return fixed_initial
            _capture_initial_visual_feedback(env, obs, config, args, args)
            def request():
                code, _, _ = _query_initial_code(args, config, obs)
                return Plan("\n".join(_extract_code(code)), "native_initial")
            return queried(f"initial-{seed}", request)

        def replan(action, cp, view):
            key_hint = f"{key}-turn-{counts['turns']}"
            active_tape = source if before_fork else tape
            if active_tape.get("prompt_version", 1) == 1:
                # Reconstruct a pre-change request only on a historical tape.
                archived_view = dict(view)
                archived_view.pop("block_console", None)
                with patch.object(env, "_full_prompt", obs["full_prompt"]):
                    return queried(key_hint, lambda: planner(action, cp, archived_view))
            return queried(key_hint, lambda: planner(action, cp, view))

        def policy_action(z):
            nonlocal before_fork, repairs, chose_close, close
            i = counts["decisions"]
            previous = lookup("decisions")
            state = physics_state(low)
            if previous:
                assert previous["state"] == state
                # Restore wall-clock age of occluded objects on verified replay.
                for color, data in z["cubes"].items():
                    data["age_s"] = previous["z"]["cubes"][color]["age_s"]
                assert previous["z"] == z
            flags = signals(z, close)
            if z["previous_call_returned"] is False:
                flags.append("previous motion failed")
            active = after_fork if after_fork and fork and i > fork[0] else policy
            weights = (1., 0., 0.)
            if active == "rule" and flags:
                weights = (0., 0., 1.) if repairs else (0., 1., 0.)
            elif active == "explore":
                weights = (.2, .4, .4) if flags else (.9, .06, .04)
            action = str(rng.choice(ACTIONS, p=weights))
            if fork and i == fork[0]:
                assert before_fork and previous is not None
                before_fork = False
                action = fork[1]
                weights = tuple(float(a == action) for a in ACTIONS)
            elif previous:
                assert previous["action"] == action
            append("decisions", dict(state=state, step=low._sim_step_count, z=z, flags=flags,
                                     action=action, probability=weights[ACTIONS.index(action)]))
            if inspect_decision is not None:
                inspect_decision(low, i, start, tape)
            if action != "continue":
                repairs += 1
            chose_close = z if action == "continue" and z["pending"]["tool"] == "close_gripper" else False
            return action

        def instrument(name, fn):
            @wraps(fn)
            def call(*args, **kwargs):
                nonlocal close, chose_close
                if name in ("open_gripper", "close_gripper"):
                    value = fn(*args, **kwargs)
                    close = chose_close if name == "close_gripper" else None
                    chose_close = False
                    return value
                if name not in ("get_object_pose", "sample_grasp_pose"):
                    return fn(*args, **kwargs)
                old = lookup("perception")
                desc = dict(name=name, arguments=resolved_call(name, fn, args, kwargs).arguments,
                            step=low._sim_step_count)
                if old:
                    assert all(desc[k] == old[k] for k in desc)
                    if "error" in old:
                        low.get_camera_observation()
                        assert physics_state(low) == old["state"]
                        append("perception", old)
                        raise ValueError(old["error"])
                    result = replay_perception(low, old)
                    append("perception", old)
                    return result
                try:
                    result = fn(*args, **kwargs)
                except ValueError as exc:
                    append("perception", dict(**desc, state=physics_state(low), error=str(exc)))
                    raise
                append("perception", dict(**desc, state=physics_state(low),
                                          result=[None if x is None else np.asarray(x).tolist() for x in result]))
                return result
            return call

        functions = {name: instrument(name, fn) for name, fn in api.functions().items()}
        context.enter_context(patch.object(api, "functions", lambda: functions))
        trace = record_episode(env, initial, policy_action, replan, timeout_s=None)
        if before_fork:
            raise RuntimeError("Episode ended before the requested decision")
        if any(n != len(tape[k]) for k, n in counts.items()):
            raise RuntimeError("Episode ended before the saved prefix")
        report = dict(split="train", case=case, seed=seed, policy=policy, fork=fork, after_fork=after_fork,
                      prompt_version=tape.get("prompt_version", 1),
                      start=start, trace=trace, tape=tape)
        if fork:
            i = fork[0]
            if repeat is not None:
                report["repeat"] = repeat
            report["from_decision_s"] = (trace["timing"]["total_ns"] - trace["decisions"][i]["start_ns"]) / 1e9
            if "trace" in parent:
                report["comparable_total_s"] = parent["trace"]["decisions"][i]["start_ns"] / 1e9 + report["from_decision_s"]
        save(dest, report)
        print("COMPLETE", key, trace["status"], trace["success"], len(trace["decisions"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, choices=range(61), metavar="0..60")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--decision", type=int, help="Compare the other two actions at this recorded decision")
    parser.add_argument("--action", choices=ACTIONS)
    args = parser.parse_args()
    if args.decision is not None or args.action:
        if None in (args.decision, args.seed, args.case):
            parser.error("A fork needs --seed, --case and --decision")
    for s, seed in enumerate(SEEDS):
        for c, case in enumerate(CASES):
            if args.seed not in (None, seed) or args.case not in (None, case):
                continue
            policy = POLICIES[(s+c) % 3]
            if args.decision is None:
                collect(case, seed, policy, args.limit)
            else:
                parent = json.loads((OUT / f"{case}-{seed}-{policy}.json").read_text())
                original = parent["trace"]["decisions"][args.decision]["choice"]
                for action in ACTIONS:
                    if action == args.action or (args.action is None and action != original):
                        collect(case, seed, policy, args.limit, (args.decision, action))


if __name__ == "__main__":
    main()
