"""Compare one early choice with native block-end feedback from two saved checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
from functools import wraps
import json
import multiprocessing
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from .checkpoint import physics_state
from .gemini import replacement_planner
from .hook import MOTIONS, resolved_call, run_supervised
from .observation import ObservationHistory, cube_estimates, read_sensors
from .opportunity_pilot import ROOT, StudyBudget, replay_perception, transport
from .pilot import environment, save
from .pilot_live import check_program
from .recovery_variation import install


OUT = Path(__file__).with_name("matched_episode_results")
CASES = {"release": ("stale-8", "stale", 8, 4), "grasp": ("compound-first-7", "missed", 7, 3)}
ACTIONS = ("continue", "quick_fix", "replan")
PERCEPTION = ("sample_grasp_pose", "get_object_pose")


class Verified(Exception):
    pass


class BlockLimit(Exception):
    pass


def prefix_seconds(case, source, index):
    if case == "release":
        initial = source["generations"][0]
        return source["motions"][index]["at_s"] + initial["http_s"] - (initial["end_s"]-initial["begin_s"])
    # Prefix up to the first close is identical to the native reverse episode.
    # The stress probe replayed that portion, including its initial model call.
    parent = json.loads((ROOT / "missed-7.json").read_text())
    return parent["motions"][1]["at_s"] + source["motions"][index]["at_s"] - source["motions"][1]["at_s"]


def run(job):
    case, action, repeat, mode, limit = job
    from capx.envs.trial import MULTITURN_LIMIT
    file, task, seed, index = CASES[case]
    source = json.loads((ROOT / (file+".json")).read_text())
    target = source["motions"][index]
    key = f"{case}-{repeat}-{action}"
    dest = OUT / (key+".json")
    OUT.mkdir(exist_ok=True)
    prior = json.loads(dest.read_text()) if mode in ("live","resume-verify") and dest.exists() else None
    if prior and prior.get("complete"):
        return
    turn_log, perceptions, events = [], [], []
    tape_path = OUT / (key+"-perception.json")
    tape = json.loads(tape_path.read_text()) if mode in ("live","resume-verify") and tape_path.exists() else []
    prefix_tools = iter(source["tools"])
    marker = None
    started = None
    waiting = restored = 0.
    first_stack = None
    view = {}
    memory = ObservationHistory()
    initial = source["blocks"][0]["code"]
    check_program(initial)
    row_index = 0
    def elapsed():
        return time.monotonic()-started-waiting+restored

    with ExitStack() as taps:
        lock = taps.enter_context((OUT / "simulator.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        env = environment(task, seed)
        low, api = env.low_level_env, env._apis["FrankaControlApi"]
        taps.callback(low.robosuite_env.close)
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
        api.cfg = None
        env.reset(options={"trial":seed}, seed=seed)
        assert physics_state(low) == source["start"]
        if case == "grasp":
            install(taps, low, seed, events)
        planner = replacement_planner(env, archived_quick_fix=True)

        def decide(cp):
            nonlocal row_index, started, marker
            if started is not None:
                return "continue"
            row = source["motions"][row_index]
            camera, grip = read_sensors(env)
            z = memory.build(cp, cube_estimates(camera), grip, row["at_s"], "continue" if row_index else None)
            assert row["step"] == low._sim_step_count and row["state"] == physics_state(low)
            assert z == row["observation"]
            row_index += 1
            if row["index"] != index:
                return "continue"
            marker = row["state"]
            view.update(rgb=camera["images"]["rgb"], gripper_xyz_wxyz_opening=grip, supervisor_observation=z)
            if mode == "verify":
                raise Verified
            started = time.monotonic()
            return action

        def tool(name, fn):
            @wraps(fn)
            def execute(*args, **kwargs):
                nonlocal first_stack, restored
                call = resolved_call(name, fn, args, kwargs)
                if started is None or mode == "archive":
                    old = next(prefix_tools)
                    assert old["name"] == name and old["arguments"] == call.arguments and old["step"] == low._sim_step_count
                    if name in PERCEPTION:
                        return replay_perception(low, old)
                if started is not None and name in PERCEPTION:
                    pos = len(perceptions)
                    rec = dict(name=name, arguments=call.arguments, step=low._sim_step_count)
                    t = time.monotonic()
                    if pos < len(tape):
                        old = tape[pos]
                        assert all(rec[k] == old[k] for k in rec)
                        if "error" in old:
                            low.get_camera_observation()
                            assert old["state"] == physics_state(low)
                            perceptions.append(old)
                            restored += old["seconds"] - (time.monotonic()-t)
                            raise ValueError(old["error"])
                        value = replay_perception(low, old)
                        restored += old["seconds"] - (time.monotonic()-t)
                        perceptions.append(old)
                        return value
                    try:
                        value = fn(*args, **kwargs)
                    except ValueError as exc:
                        rec["error"] = str(exc)
                        raise
                    else:
                        rec["result"] = [np.asarray(v).tolist() for v in value]
                        return value
                    finally:
                        rec.update(state=physics_state(low), seconds=time.monotonic()-t)
                        perceptions.append(rec)
                        save(tape_path, perceptions)
                value = fn(*args, **kwargs)
                if started is not None and name in MOTIONS and first_stack is None and low.task_completed():
                    first_stack = elapsed()
                return value
            return execute

        def replace(selected, cp, obs):
            nonlocal waiting, restored
            assert started is not None
            g = dict(action=selected, automatic=cp.pending is None, reason=cp.exit_reason,
                     sim_step=low._sim_step_count, stack_before_call=bool(low.task_completed()))
            def send(url, **kwargs):
                nonlocal waiting, restored
                archive = mode == "archive"
                stage = (source["generations"][len(turn_log)+1]["key"] if archive
                         else f"{key}-turn-{len(turn_log)}")
                if prior and len(turn_log) == len(prior["turns"]):
                    assert prior["state"] == marker and prior["steps"] == low._sim_step_count
                    assert [r["response_id"] for r in turn_log] == [r["response_id"] for r in prior["turns"]]
                    restored += prior["decision_to_terminal_s"] - elapsed()
                    if mode == "resume-verify":
                        raise Verified
                fcntl.flock(lock, fcntl.LOCK_UN)
                t = time.monotonic()
                try:
                    result, item = transport(stage, url, allow_submit=mode=="live",
                                             directory=ROOT if archive else OUT, limit=limit, **kwargs)
                    measured = time.monotonic()-t
                    restored += max(0., item["seconds"]-measured)
                    g.update(response_id=item["reply"]["id"], http_s=item["seconds"], request=item["sha256"])
                    return result
                finally:
                    wait_start = time.monotonic()
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    waiting += time.monotonic()-wait_start
            with patch("requests.post", side_effect=send):
                answer = planner(selected, cp, obs)
            g.update(regenerated=answer.program is not None)
            turn_log.append(g)
            if answer.program is not None:
                if len(turn_log) > MULTITURN_LIMIT:
                    raise BlockLimit
                check_program(answer.program)
            return answer.program

        functions = {name: tool(name, fn) for name, fn in api.functions().items()}
        taps.enter_context(patch.object(api, "functions", lambda: functions))
        try:
            status = run_supervised(env, initial, decide, replace, observe=lambda _:view,
                                    timeout_s=None, finish_on_stack=False)
        except Verified:
            print("VERIFIED", case, marker, flush=True)
            return
        except BlockLimit:
            status = "native_block_limit"
        except StudyBudget:
            status = "allowance_exhausted"
        assert marker == target["state"]
        seconds = elapsed()
        complete = status != "allowance_exhausted"
        row = dict(case=case, action=action, repeat=repeat, source=file, state=marker, complete=complete,
                   status=status, success=bool(low.task_completed()) if complete else None,
                   initial_plan_s=source["generations"][0]["http_s"], prefix_s=prefix_seconds(case, source,index),
                   decision_to_terminal_s=seconds, first_stack_s=first_stack, scheduler_wait_s=waiting,
                   restored_s=restored, turns=turn_log, evaluator_events=events, steps=low._sim_step_count)
        if prior:
            row["resumed_after_turns"] = len(prior["turns"])
            if prior["first_stack_s"] is not None:
                row["first_stack_s"] = prior["first_stack_s"]
        if mode == "archive":
            assert row["success"] == source["success"]
            assert [g["response_id"] for g in turn_log] == [g["response_id"] for g in source["generations"][1:]]
            print("VERIFIED archived native feedback sequence", flush=True)
        else:
            save(dest, row)
            print("EPISODE", key, status, row["success"], round(seconds,1), len(turn_log), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("verify","archive","live","resume-verify"))
    p.add_argument("--repeat", type=int, choices=(1,2,3))
    p.add_argument("--limit", type=int, default=0, choices=range(81), metavar="0..80")
    args = p.parse_args()
    if args.mode == "archive":
        run(("release","continue",1,"archive",0))
    elif args.mode == "verify":
        for case in CASES:
            run((case,"continue",1,"verify",0))
    elif args.mode == "resume-verify":
        for path in OUT.glob("*.json"):
            record = json.loads(path.read_text())
            if isinstance(record,dict) and record.get("complete") is False:
                run((record["case"],record["action"],record["repeat"],"resume-verify",0))
    else:
        # Rotate action order within each repeat; overlap only planner waits.
        order = []
        for r in ([args.repeat] if args.repeat else [1,2,3]):
            for c, case in enumerate(CASES):
                for i in range(3):
                    order.append((case,ACTIONS[(i+r+c-1)%3],r,"live",args.limit))
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as workers:
            list(workers.map(run, order))


if __name__ == "__main__":
    main()
