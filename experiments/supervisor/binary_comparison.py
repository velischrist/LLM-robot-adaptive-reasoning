"""Full native CaP-X trials paired with an online Continue/Replan camera rule."""

import argparse
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from copy import deepcopy
from functools import wraps
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np

from .camera_rule import CameraRule
from .checkpoint import physics_state
from .gemini import replacement_planner
from .hook import resolved_call
from .opportunity_pilot import transport
from .pilot import digest, environment, save, task_config_path
from .pilot_live import check_program
from .trajectory import Plan, record_episode


OUT = Path(__file__).with_name("binary_results")
SEEDS = range(34, 40)
CASES = ("ordinary", "stale")


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def episode(case, seed, arm, limit, *, fork=None, archive=None, scene=None):
    from capx.envs import trial
    from capx.envs.launch import LaunchArgs
    from capx.utils.launch_utils import _extract_code, _load_config

    archive = OUT if archive is None else archive
    output = archive if fork is None else fork.output
    output.mkdir(exist_ok=True)
    key = f"{case}-{seed}-{arm}"
    if fork is not None and getattr(fork, "draw", 0):
        key += f"-draw-{fork.draw}"
    path = output / (key + ".json")
    if path.exists():
        return
    tape_path = output / (key + "-tape.json")
    tape = read(tape_path, {"perception": [], "turns": []})
    reference = read(archive / f"{case}-{seed}-native-tape.json") if arm == "rule" else None
    if fork is not None:
        reference = fork.reference
    if arm == "rule" and reference is None:
        raise ValueError("Run the native member of the pair first")
    counts = dict(perception=0, turns=0)
    credit = dict(perception=0., model=0.)
    divergence = None
    warnings = []
    model_stage = "initial"
    env = environment(case, seed) if scene is None else scene.environment(case, seed)
    low, api = env.low_level_env, env._apis["FrankaControlApi"]
    started = ended = None
    blocks = []
    decisions = []
    first_state = None

    def append(kind, row):
        i = counts[kind]
        if i == len(tape[kind]):
            tape[kind].append(row)
            save(tape_path, tape)
        else:
            require_tape(row == tape[kind][i], fork, (key, kind, i, dict(counts)))
        counts[kind] += 1

    def prior(kind, fields):
        nonlocal divergence
        i = counts[kind] if scene is None else scene.query_index(kind, fields, counts, low)
        if i < len(tape[kind]):
            row = tape[kind][i]
            require_tape(all(row[k] == v for k, v in fields.items()), fork, (key, kind, i, dict(counts)))
            if fork is not None and divergence is None:
                require_tape(row == reference[kind][i], fork, (key, kind, i, dict(counts)))
            return row
        if reference is not None and divergence is None:
            if i < len(reference[kind]):
                row = reference[kind][i]
                if all(row[k] == v for k, v in fields.items()):
                    return row
            if fork is not None:
                raise ValueError(f"{key} diverged from archived {kind} at {i} before chosen action")
            divergence = f"native {kind} differs at {i}"
        return None

    def model_post(url, **kwargs):
        body = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        fields = dict(request=digest(body), stage=model_stage)
        old = prior("turns", fields) if scene is None else scene.checked(prior, "turns", fields)
        idx = counts["turns"]
        name = old["key"] if old else (f"initial-{seed}" if idx == 0 else f"{key}-turn-{idx}")
        bank = archive if fork is not None and divergence is None else output
        cached = (bank / "generations" / f"{name}-{fields['request']}.json").exists()
        start = monotonic()
        resp, item = transport(name, url, directory=bank, limit=limit, allow_submit=old is None, **kwargs)
        if cached:
            credit["model"] += item["seconds"] - (monotonic() - start)
        append("turns", dict(**fields, key=name, id=item["reply"]["id"], seconds=item["seconds"]))
        return resp

    def sampled(name, fn):
        @wraps(fn)
        def call(*args, **kwargs):
            fields = dict(name=name, arguments=resolved_call(name, fn, args, kwargs).arguments,
                          step=low._sim_step_count, state=physics_state(low))
            old = prior("perception", fields) if scene is None else scene.checked(prior, "perception", fields)
            start = monotonic()
            if old is not None:
                low.get_camera_observation()
                require_tape(physics_state(low) == old["after"], fork, (key, "perception-after", dict(counts)))
                result = [None if x is None else np.asarray(x) for x in old["result"]]
                row = old
                credit["perception"] += old["seconds"] - (monotonic() - start)
            else:
                out, err = StringIO(), StringIO()
                error = None
                with redirect_stdout(out), redirect_stderr(err):
                    try:
                        result = fn(*args, **kwargs)
                    except ValueError as exc:
                        error, result = str(exc), []
                row = dict(**fields, after=physics_state(low), seconds=monotonic()-start,
                           stdout=out.getvalue(), stderr=err.getvalue(), error=error,
                           result=[None if x is None else np.asarray(x).tolist() for x in result])
            import sys
            print(row["stdout"], end="")
            print(row["stderr"], end="", file=sys.stderr)
            append("perception", row)
            if row["error"] is not None:
                raise ValueError(row["error"])
            return tuple(result)
        return call

    def reset_layout(reset, *args, **kwargs):
        nonlocal started, first_state
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
        api.cfg = None
        obs, info = reset(*args, **kwargs)
        first_state = physics_state(low)
        started = monotonic()
        return obs, info

    try:
        with ExitStack() as context:
            temp = context.enter_context(TemporaryDirectory())
            config_case = case if scene is None else scene.config_case
            args = LaunchArgs(config_path=str(task_config_path(config_case)), output_dir=temp, record_video=False)
            factory, config, _ = _load_config(args)
            config["output_dir"] = temp
            functions = {k: sampled(k, f) if k in ("get_object_pose", "sample_grasp_pose") else f
                         for k, f in api.functions().items()}
            context.enter_context(patch.object(api, "functions", lambda: functions))
            reset = env.reset
            context.enter_context(patch.object(env, "reset", lambda *a, **kw: reset_layout(reset, *a, **kw)))
            query = trial._query_model

            def queried(*a, **kw):
                with patch("requests.post", side_effect=model_post):
                    return query(*a, **kw)
            context.enter_context(patch.object(trial, "_query_model", queried))
            if arm == "native":
                step, handle = env.step, trial._handle_multi_turn_step

                def execute(code):
                    nonlocal ended, model_stage
                    check_program(code)
                    blocks.append(code)
                    result = step(code)
                    ended = monotonic()
                    model_stage = "automatic"
                    return result

                def feedback(*a, **kw):
                    nonlocal ended
                    result = handle(*a, **kw)
                    ended = monotonic()
                    if archive != OUT:
                        from inspect import signature
                        fields = signature(handle).bind(*a, **kw).arguments
                        info = fields["info_step"]
                        if info["stderr"] and tape["turns"]:
                            # An IPC traceback has different implementation frames. Archive what
                            # the upstream trial actually supplied at this exact request.
                            capture = output / f"{key}-console.json"
                            by_request = read(capture, {})
                            by_request[tape["turns"][counts["turns"] - 1]["request"]] = dict(
                                state=physics_state(low), stdout=info["stdout"], stderr=info["stderr"])
                            save(capture, by_request)
                    return result
                context.enter_context(patch.object(env, "step", execute))
                context.enter_context(patch.object(trial, "_handle_multi_turn_step", feedback))
                report = trial._run_single_trial(env, seed, args, config, factory["cfg"]["multi_turn_prompt"])
                status = "horizon" if report.truncated else ("finish" if report.num_finishes else "block_limit")
                initial_code = blocks[0]
            else:
                obs, _ = env.reset(seed=seed, options={"trial":seed})
                obs["full_prompt"] = deepcopy(obs["full_prompt"])
                rule = CameraRule()
                planner_options = {"explain_interruption": getattr(fork, "explain_interruption", False)}
                if getattr(fork, "include_target_evidence", False):
                    planner_options["include_target_evidence"] = True
                if getattr(fork, "grasp_check", None):
                    planner_options["grasp_check"] = fork.grasp_check
                if getattr(fork, "carry_handoff", False):
                    planner_options["carry_handoff"] = True
                planner = replacement_planner(env, **planner_options)

                def initial(*_):
                    trial._capture_initial_visual_feedback(env, obs, config, args, args)
                    raw, _, _ = trial._query_initial_code(args, config, obs)
                    code = "\n".join(_extract_code(raw))
                    check_program(code)
                    if fork is not None:
                        fork.verify_initial(first_state, code, tape["turns"][0])
                    return Plan(code, "native_initial")

                def decide(z):
                    nonlocal divergence
                    z["choices"] = ["continue", "replan"]
                    action = rule(z) if fork is None else fork.decide(z, low, tape, counts, credit)
                    if action == "replan":
                        warnings.append(dict(step=low._sim_step_count, state=physics_state(low)))
                    if divergence is None:
                        if fork is not None and getattr(fork, "fresh_suffix", False):
                            divergence = "independent continuation at matched fork"
                        elif fork is not None and hasattr(fork, "reference_choice"):
                            if action != fork.reference_choice():
                                divergence = "policy choice differs from paired reference"
                        elif fork is not None and getattr(fork, "draw", 0) and fork.seen == fork.index + 1:
                            divergence = "independent continuation at matched fork"
                        elif action == "replan":
                            divergence = "camera rule interrupted" if fork is None else "paired transport interrupted"
                    return action

                def plan(action, checkpoint, view):
                    nonlocal model_stage
                    assert action == "replan"
                    model_stage = "automatic" if checkpoint.pending is None else "supervisor"
                    if fork is not None and divergence is None and hasattr(fork, "matched_console"):
                        fork.matched_console(low, view, counts["turns"], model_stage)
                    if fork is not None and divergence is None and hasattr(fork, "matched_frame"):
                        with fork.matched_frame(env, counts["turns"], model_stage):
                            result = planner(action, checkpoint, view)
                    else:
                        result = planner(action, checkpoint, view)
                    if result.program is not None:
                        check_program(result.program)
                    return result
                # The recorder ends its clock at termination, before worker cleanup.
                runner_start = monotonic()
                sensor_options = {} if fork is None else {"sensors": fork.sensors}
                if getattr(fork, "include_live_bindings", False):
                    sensor_options["include_live_bindings"] = True
                trace = record_episode(env, initial, decide, plan, four_fields=getattr(fork, "four_fields", False), **sensor_options)
                ended = runner_start + trace["timing"]["total_ns"] / 1e9
                initial_code = trace["plans"][0]["program"]
                status, decisions = trace["status"], trace["decisions"]
            assert all(counts[k] == len(tape[k]) for k in counts)
            assert started is not None and ended is not None
            raw_s = ended-started
            row = dict(case=case, seed=seed, arm=arm, start=first_state, status=status,
                       success=bool(low.task_completed()), total_s=raw_s+sum(credit.values()),
                       measured_s=raw_s, replay_adjustment_s=credit, initial_program=initial_code,
                       initial_id=tape["turns"][0]["id"], turns=tape["turns"], warnings=warnings,
                       first_divergence=divergence, decisions=decisions, final_state=physics_state(low))
            if fork is not None:
                fork.finish(row, trace, tape, credit)
            if scene is not None:
                scene.finish(row, tape)
                scene.verify_programs(row, blocks)
            save(path, row)
            print("COMPLETE", key, row["success"], round(row["total_s"],1), divergence, flush=True)
    finally:
        low.robosuite_env.close()


class ReplayIntegrityError(BaseException):
    """Stop the host trial before a recorder error can reach generated Python as a tool result."""


def require_tape(ok, fork, details):
    if not ok:
        if getattr(fork, "strict_tape", False):
            raise ReplayIntegrityError(details)
        raise AssertionError(details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    for seed in SEEDS:
        for case in (CASES if seed % 2 == 0 else CASES[::-1]):
            for arm in ("native", "rule"):
                episode(case, seed, arm, args.limit)
