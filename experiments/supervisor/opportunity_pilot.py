"""Observe native CaP-X episodes on training layouts before attempting early repairs."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import requests

from .checkpoint import physics_state
from .hook import Checkpoint, MOTIONS, resolved_call
from .observation import ObservationHistory, cube_estimates, read_sensors
from .pilot import digest, environment, save, task_config_path
from .pilot_live import check_program


ROOT = Path(__file__).with_name("opportunity_results")
SEEDS = (7, 8, 9)
CASES = ("ordinary", "stale", "missed")  # "missed" selects native reverse stack; no engineered miss.
POST = requests.post


class StudyBudget(RuntimeError):
    pass


def xyz(env):
    p = env.low_level_env.get_observation()["cube_poses"]
    return {c: p[k][:3].tolist() for c, k in (("red", "primary"), ("green", "secondary"))}


def replay_perception(low, log):
    """Keep the upstream sensor refresh and console diagnostics when reusing a sampled result."""
    low.get_camera_observation()
    assert log["state"] == physics_state(low)
    values = tuple(None if x is None else np.asarray(x) for x in log["result"])
    labels = (("Object position", "Object quaternion wxyz", "Object extent")
              if log["name"] == "get_object_pose" else ("Grasp sample position", "Grasp sample quaternion wxyz"))
    for label, value in zip(labels, values):
        if value is not None:
            print(f"{label} for {log['arguments']['object_name']}: {value}")
    return values


def signals(z, close):
    """Pre-motion screens use only current and earlier supervisor-visible measurements."""
    tool = z["pending"]["tool"]
    cubes = {c: x["xyz"] for c, x in z["cubes"].items() if x["visible"]}
    grip = np.array(z["gripper"]["xyz"])
    flags = []
    if tool == "close_gripper" and len(cubes) == 2:
        if min(np.linalg.norm(grip[:2] - p[:2]) for p in cubes.values()) > .045:
            flags.append("close away from both cubes")
    if close and len(cubes) == 2 and all(close["cubes"][c]["visible"] for c in cubes):
        rise = {c: cubes[c][2] - close["cubes"][c]["xyz"][2] for c in cubes}
        lift = grip[2] - close["gripper"]["xyz"][2]
        if lift > .06 and max(rise.values()) < .025 and tool in ("goto_pose", "open_gripper"):
            flags.append("empty lift")
        if rise["red"] > .045 and np.linalg.norm(grip[:2] - cubes["red"][:2]) < .06:
            if tool == "open_gripper" and np.linalg.norm(grip[:2] - cubes["green"][:2]) > .035:
                flags.append("release away from green")
            elif tool == "goto_pose":
                target = z["pending"]["xyz"]
                if (target[2] < cubes["green"][2] + .10
                        and np.linalg.norm(np.subtract(target[:2], cubes["green"][:2])) > .035):
                    flags.append("low placement away from green")
    return flags


def transport(key, url, *, allow_submit=True, directory=ROOT, limit=36, **kwargs):
    if url not in ("http://localhost:8110/chat/completions", "http://127.0.0.1:8110/chat/completions"):
        raise RuntimeError("Unexpected planner destination")
    payload = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
    signature = digest(payload)
    if any(field in json.dumps(payload) for field in ("cube_disturbance", "actual_delta_xy_m", "requested_delta_xy_m")):
        raise RuntimeError("Evaluator fields in planner request")
    folder = directory / "generations"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{key}-{signature}.json"
    with (folder / "reservations.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = path.exists()
        if cached:
            item = json.loads(path.read_text())
            if "reply" not in item:
                raise RuntimeError(f"Unresolved submission {path.name}")
        else:
            if not allow_submit:
                raise RuntimeError(f"No recorded request for {key}")
            if len(list(folder.glob("*.json"))) >= limit:
                raise StudyBudget("Study budget reached")
            item = dict(key=key, sha256=signature, model=payload["model"], effort=payload.get("reasoning_effort"))
            with path.open("x") as f:
                json.dump(item, f)
    if not cached:
        t = time.monotonic()
        response = POST(url, **kwargs)
        item["seconds"] = time.monotonic() - t
        response.raise_for_status()
        item["reply"] = response.json()
        save(path, item)
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(item["reply"]).encode()
    return response, item


def run(case, seed, *, resume=False, first_block=False, retry_close=False):
    from capx.envs import trial
    from capx.envs.launch import LaunchArgs
    from capx.utils.launch_utils import _load_config

    class FirstBlockComplete(Exception):
        pass

    path = ROOT / (f"{case}-first-{seed}.json" if first_block else f"{case}-{seed}.json")
    if retry_close:
        if case != "compound" or not first_block:
            raise ValueError("The actuation control requires a compound first-block probe")
        path = ROOT / f"{case}-retry-{seed}.json"
    if path.exists() and json.loads(path.read_text()).get("complete"):
        return
    recovered = None
    if path.exists():
        if not resume:
            raise RuntimeError(f"Existing partial episode {path}; use --resume to verify its prefix")
        archive = ROOT / "interrupted" / path.name
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            archive.write_bytes(path.read_bytes())
        recovered = json.loads(archive.read_text())
    task = "missed" if case == "compound" else case
    env = environment(task, seed)
    low, api = env.low_level_env, env._apis["FrankaControlApi"]
    memory, history = ObservationHistory(), []
    rows, blocks, calls, tools_used = [], [], [], []
    report = dict(case=case, seed=seed, complete=False, motions=rows, blocks=blocks,
                  generations=calls, tools=tools_used, first_block_only=first_block, retry_close=retry_close)
    if recovered:
        report["resumed_blocks"] = len(recovered["blocks"])
    original = None
    stress_prefix = None
    if case == "compound":
        original = json.loads((ROOT / f"missed-{seed}.json").read_text())
        assert original["complete"]
        report["paired_native"] = f"missed-{seed}"
        prefix_path = ROOT / f"{case}-first-{seed}.json"
        if not first_block and prefix_path.exists():
            stress_prefix = json.loads(prefix_path.read_text())
            assert stress_prefix["complete"]
    close = None
    t0 = time.monotonic()
    elapsed = lambda: time.monotonic() - t0
    reset, step, query = env.reset, env.step, trial._query_model

    def reset_layout(*a, **kw):
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
        api.cfg = None
        result = reset(*a, **kw)
        report.update(start=physics_state(low), initial_xyz=xyz(env))
        if case == "compound":
            assert report["start"] == original["start"]
            from .recovery_variation import install
            report["evaluator_events"] = []
            install(taps, low, seed, report["evaluator_events"])
        return result

    def observed_step(code):
        check_program(code)
        block = dict(code=code, begin_s=elapsed(), first_motion=len(rows))
        blocks.append(block)
        result = step(code)
        info = result[-1]
        block.update(end_s=elapsed(), motion_count=len(rows)-block["first_motion"],
                     task_completed=bool(info["task_completed"]), rc=info["sandbox_rc"],
                     stderr=info["stderr"], final_xyz=xyz(env))
        if recovered and len(blocks) <= len(recovered["blocks"]):
            old = recovered["blocks"][len(blocks)-1]
            assert all(old[k] == block[k] for k in ("code", "motion_count", "task_completed", "rc", "final_xyz"))
        save(path, report)
        if first_block:
            raise FirstBlockComplete
        return result

    def observed_query(args, messages):
        key = f"init-{seed}" if not blocks else f"{case}-{seed}-feedback-{len(blocks)}"
        def send(url, **kwargs):
            before = elapsed()
            submission = key
            if recovered and len(blocks) == len(recovered["blocks"]):
                submission += "-resumed"
            response, item = transport(submission, url, allow_submit=not first_block and not (original and not blocks),
                                       **kwargs)
            calls.append(dict(key=key, bank_key=submission, response_id=item["reply"]["id"], http_s=item["seconds"],
                              sha256=item["sha256"], begin_s=before, end_s=elapsed()))
            save(path, report)
            return response
        with patch("requests.post", side_effect=send):
            return query(args, messages)

    def tap(name, fn):
        @wraps(fn)
        def wrapped(*a, **kw):
            nonlocal close
            call = resolved_call(name, fn, a, kw)
            tool = dict(block=len(blocks), step=low._sim_step_count, **asdict(call))
            tools_used.append(tool)
            paired = original is not None and not report["evaluator_events"]
            saved = original if paired else None
            if stress_prefix and len(blocks) == 1:
                saved = stress_prefix
            if recovered and len(blocks) <= len(recovered["blocks"]):
                saved = recovered
            if saved:
                archived = saved["tools"][len(tools_used)-1]
                assert all(archived[k] == v for k, v in tool.items())
            if name in MOTIONS:
                camera, grip = read_sensors(env)
                cp = Checkpoint(call, tuple(history), blocks[-1]["code"])
                z = memory.build(cp, cube_estimates(camera), grip, elapsed(), "continue" if rows else None)
                row = dict(index=len(rows), block=len(blocks), step=low._sim_step_count,
                           at_s=elapsed(), observation=z, flags=signals(z, close), evaluation_xyz=xyz(env),
                           state=physics_state(low))
                rows.append(row)
                if saved:
                    assert row["state"] == saved["motions"][row["index"]]["state"]
                if name == "close_gripper":
                    close = z
                elif name == "open_gripper":
                    close = None
            try:
                if saved and name in ("get_object_pose", "sample_grasp_pose"):
                    result = replay_perception(low, archived)
                else:
                    result = fn(*a, **kw)
                    if retry_close and paired and name == "close_gripper":
                        report["control_retry_step"] = low._sim_step_count
                        fn(*a, **kw)
            except Exception as exc:
                if name in MOTIONS:
                    history.append((call, f"{type(exc).__name__}: {exc}"))
                raise
            if name in MOTIONS:
                history.append((call, "returned"))
            elif name in ("get_object_pose", "sample_grasp_pose"):
                tool["result"] = [np.asarray(v).tolist() for v in result]
                tool["state"] = physics_state(low)
            return result
        return wrapped

    try:
        with TemporaryDirectory() as output, ExitStack() as taps:
            args = LaunchArgs(config_path=str(task_config_path(task)), record_video=False, output_dir=output)
            _, config, _ = _load_config(args)
            funcs = {k: tap(k, f) for k, f in api.functions().items()}
            for owner, name, value in ((api, "functions", lambda: funcs), (env, "reset", reset_layout),
                                       (env, "step", observed_step), (trial, "_query_model", observed_query)):
                taps.enter_context(patch.object(owner, name, value))
            try:
                summary = trial._run_single_trial(env, seed, args, config, env.cfg.multi_turn_prompt)
            except FirstBlockComplete:
                report.update(complete=True, success=blocks[0]["task_completed"], wall_s=elapsed())
                save(path, report)
                print("FIRST BLOCK", case, seed, report.get("evaluator_events", []), flush=True)
                return
            report.update(complete=True, success=bool(summary.task_completed), regenerations=summary.num_regenerations,
                          finishes=summary.num_finishes, wall_s=elapsed(), truncated=bool(summary.truncated))
            save(path, report)
            print("EPISODE", case, seed, report["success"], len(rows), len(calls), flush=True)
    finally:
        low.robosuite_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--case", choices=(*CASES, "compound"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--first-block", action="store_true", help="Run the cached initial program with no new model calls")
    parser.add_argument("--retry-close", action="store_true", help="Diagnostic actuation retry after the first missed close")
    args = parser.parse_args()
    for seed in (args.seed,) if args.seed else SEEDS:
        for case in (args.case,) if args.case else CASES:
            run(case, seed, resume=args.resume, first_block=args.first_block, retry_close=args.retry_close)


if __name__ == "__main__":
    main()
