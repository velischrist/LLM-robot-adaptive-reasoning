"""Replay a recorded native prefix and try one early intervention from the same state."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import time
from unittest.mock import patch

import numpy as np

from .checkpoint import physics_state
from .gemini import replacement_planner
from .hook import run_supervised
from .observation import ObservationHistory, cube_estimates, read_sensors
from .opportunity_audit import visible_flags
from .opportunity_pilot import ROOT, StudyBudget, replay_perception, transport
from .pilot import Unfinished, environment, save
from .pilot_live import check_program


def run(case, seed, index, action):
    path = ROOT / f"{case}-{seed}.json"
    if not path.exists() and case == "compound":
        path = ROOT / f"{case}-first-{seed}.json"
    source = json.loads(path.read_text())
    target = source["motions"][index]
    key = f"branch-{case}-{seed}-{index}-{action}"
    dest = ROOT / (key + ".json")
    if dest.exists():
        return
    env = environment("missed" if case == "compound" else case, seed)
    low, api = env.low_level_env, env._apis["FrankaControlApi"]
    memory = ObservationHistory()
    view = {}
    plan = replacement_planner(env, archived_quick_fix=True)
    tool_log = iter(source["tools"])
    block, motion = 0, 0
    started = None
    response = {}
    turns, events = [], []
    last_close = None
    fix_used = False
    previous_choice = None
    recorder = None
    caption = ""

    def frame(rgb, repeat=1):
        from PIL import Image, ImageDraw, ImageFont
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, image.height-48, image.width, image.height), fill=(24, 30, 36))
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
        draw.text((10, image.height-37), caption, fill="white", font=font)
        for _ in range(repeat):
            recorder.append_data(np.asarray(image))

    def decide(cp):
        nonlocal motion, started, last_close, fix_used, previous_choice, caption
        if started is not None and action != "mixed":
            return "continue"
        camera, grip = read_sensors(env)
        z = memory.build(cp, cube_estimates(camera), grip, time.monotonic(), previous_choice)
        view.update(rgb=camera["images"]["rgb"], gripper_xyz_wxyz_opening=grip, supervisor_observation=z)
        flags = visible_flags(z, last_close)
        call = z["pending"]["tool"]
        if started is not None:
            local = {"red release off target", "release away from green", "low placement away from green"}
            choose = "quick_fix" if not fix_used and local.intersection(flags) else "continue"
            if choose == "quick_fix":
                fix_used = True
            events.append(dict(step=low._sim_step_count, pending=call, action=choose, flags=flags))
            if choose == "continue":
                if call == "close_gripper":
                    last_close = z
                elif call == "open_gripper":
                    last_close = None
            previous_choice = choose
            return choose
        row = source["motions"][motion]
        if row["step"] != low._sim_step_count or row["state"] != physics_state(low):
            raise AssertionError((motion, row["step"], low._sim_step_count,
                                  row["observation"]["gripper"], z["gripper"], api.cfg))
        assert z["pending"] == row["observation"]["pending"]
        for color in ("red", "green"):
            observed, archived = z["cubes"][color], row["observation"]["cubes"][color]
            assert observed["visible"] == archived["visible"]
            if observed["visible"]:
                assert np.allclose(observed["xyz"], archived["xyz"], atol=1e-6)
        motion += 1
        if action == "frames":
            from PIL import Image
            folder = ROOT / f"{case}-{seed}-frames"
            folder.mkdir(exist_ok=True)
            Image.fromarray(camera["images"]["rgb"]).save(folder / f"motion-{motion-1}.png")
            caption = f"Before motion {motion}: {call}"
            if call == "open_gripper" and motion > 1 and all(p["visible"] for p in z["cubes"].values()):
                cubes = z["cubes"]
                gap = np.linalg.norm(np.subtract(cubes["red"]["xyz"][:2], cubes["green"]["xyz"][:2]))
                caption = f"Before release: red and green {100*gap:.1f} cm apart (camera)"
            frame(camera["images"]["rgb"], repeat=23 if call == "open_gripper" and motion > 1 else 8)
            if motion-1 == index:
                raise Unfinished("prefix verified")
        if motion-1 != index:
            if call == "close_gripper":
                last_close = z
            elif call == "open_gripper":
                last_close = None
            previous_choice = "continue"
            return "continue"
        started = time.monotonic()
        previous_choice = "replan" if action == "mixed" else action
        events.append(dict(step=low._sim_step_count, pending=call, action=previous_choice, flags=flags))
        return previous_choice

    def replace(selected, cp, obs):
        nonlocal block
        if cp.pending is None and started is None:
            block += 1
            return source["blocks"][block]["code"]
        if cp.pending is None and action != "mixed":
            raise Unfinished(cp.exit_reason)
        if action == "mixed" and len(turns) >= 5:
            raise Unfinished("diagnostic five-turn limit")
        def send(url, **kwargs):
            stage = f"{key}-{len(turns)}" if action == "mixed" else key
            outbound, item = transport(stage, url, **kwargs)
            response.update(id=item["reply"]["id"], inference_s=item["seconds"], request_sha256=item["sha256"])
            return outbound
        with patch("requests.post", side_effect=send):
            answer = plan(selected, cp, obs)
        if answer.program is not None:
            check_program(answer.program)
        response["program"] = answer.program
        turns.append(dict(action=selected, automatic=cp.pending is None, **response))
        return answer.program

    def playback(name, fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if started is None:
                log = next(tool_log)
                assert log["name"] == name and log["step"] == low._sim_step_count
                if name in ("get_object_pose", "sample_grasp_pose"):
                    return replay_perception(low, log)
            return fn(*args, **kwargs)
        return wrapper

    try:
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(seed).state
        api.cfg = None
        env.reset(options={"trial": seed}, seed=seed)
        assert physics_state(low) == source["start"]
        with ExitStack() as taps:
            if action == "frames":
                import imageio.v2 as iio
                recorder = iio.get_writer(ROOT / f"{case}-{seed}-prefix.mp4", fps=15, codec="libx264")
                taps.callback(recorder.close)
                step = low._do_robosuite_step
                def film(a):
                    step(a)
                    if low._sim_step_count % 3 == 0:
                        frame(env.render())
                taps.enter_context(patch.object(low, "_do_robosuite_step", film))
            if case == "compound":
                from .recovery_variation import install
                stress_events = []
                install(taps, low, seed, stress_events)
            fns = {k: playback(k, f) for k, f in api.functions().items()}
            taps.enter_context(patch.object(api, "functions", lambda: fns))
            try:
                status = run_supervised(env, source["blocks"][0]["code"], decide, replace,
                                        observe=lambda _: view, timeout_s=None)
            except (Unfinished, StudyBudget) as exc:
                status = str(exc)
        if action == "frames":
            assert status == "prefix verified"
            return
        assert (response.get("id") or status == "Study budget reached") and started is not None
        save(dest, dict(case=case, seed=seed, index=index, action=action, state=target["state"],
                        status=status, success=None if status == "Study budget reached" else bool(low.task_completed()),
                        remaining_s=time.monotonic()-started,
                        turns=turns, decisions=events, evaluator_events=stress_events if case == "compound" else [],
                        **response))
        print("BRANCH", key, status, flush=True)
    finally:
        low.robosuite_env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("seed", type=int)
    p.add_argument("index", type=int)
    p.add_argument("actions", nargs="+", choices=("quick_fix", "replan", "mixed", "frames"))
    a = p.parse_args()
    for action in a.actions:
        run(a.case, a.seed, a.index, action)
