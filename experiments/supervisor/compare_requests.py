"""Capture both feedback requests at shifted layout 1, with no model connection."""

import argparse
import base64
from copy import deepcopy
from difflib import HtmlDiff, unified_diff
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np

from .action_pilot import ARCHIVE, arm
from .checkpoint import physics_state
from .gemini import ACTION_EFFORT, generate
from .pilot import environment, save, setup, task_config_path


class RequestCaptured(Exception):
    pass


def capture_request(callback):
    body = {}

    def intercept(url, **options):
        body.update(options["json"] if "json" in options else json.loads(options["data"]))
        raise RequestCaptured

    with patch("requests.post", side_effect=intercept):
        try:
            callback()
        except RequestCaptured:
            return body
    raise RuntimeError("Planner made no request")


def supervisor_request():
    env = environment("stale", 1)
    body = {}
    try:
        def replan(action, messages, _):
            body.update(capture_request(lambda: generate(messages, ACTION_EFFORT[action], raw=True)))
            raise RequestCaptured

        try:
            arm(env, "stale", 1, "replan", replan)
        except RequestCaptured:
            return env._full_prompt, body, json.loads(env.low_level_env.experiment_log_path.read_text())
        raise RuntimeError("Checkpoint made no Replan request")
    finally:
        env.low_level_env.robosuite_env.close()


def native_request(saved, output):
    from capx.envs.launch import LaunchArgs
    from capx.envs.runner import _worker_setup
    from capx.envs.trial import _handle_multi_turn_step
    from capx.utils.launch_utils import _load_config

    args = LaunchArgs(config_path=str(task_config_path("stale")))
    factory, config, _ = _load_config(args)
    # Match the saved headless fixture's simulator mode. The planner still
    # gets the task, API docs and decision settings from the native loader.
    factory["cfg"]["low_level"]["privileged"] = True
    env, template = _worker_setup(env_factory=factory)
    low = env.low_level_env
    try:
        start, program, _ = setup(env, "stale", 1)
        assert start == saved["start"] and program == saved["checkpoint"]["program"]
        # A block boundary after the first loop iteration, before placement.
        motion = "    goto_pose(position, quat, z_approach=approach)\n"
        assert program.count(motion) == 1
        prefix = program[:program.index(motion) + len(motion)] + "    break\n"
        env.enable_video_capture(True, clear=True)
        obs, _, _, _, info = env.step(prefix)
        assert info["sandbox_rc"] == 0, info["stderr"]
        assert info["stdout"] == info["stderr"] == "", "Unexpected program output at the saved lift"
        assert low._sim_step_count == saved["step"] and physics_state(low) == saved["state"]
        body = capture_request(lambda: _handle_multi_turn_step(
            env=env, obs=obs, args=args, config=config, visual_differencing_args=args,
            multi_turn_prompt=template, code_blocks=[prefix], code_block_idx=1,
            info_step=info, task_description=env._task_prompt,
            visual_feedback_imgs=[], visual_feedback_base64_history=[], stderr_history=[]))
        with imageio.get_writer(output / "shifted-checkpoint.mp4", fps=12, codec="libx264",
                                ffmpeg_params=["-movflags", "+faststart"]) as writer:
            for frame in env.get_video_frames():
                writer.append_data(np.ascontiguousarray(frame))
            last = np.ascontiguousarray(env.render())
            for _ in range(18):
                writer.append_data(last)
        return env._full_prompt, body, json.loads(low.experiment_log_path.read_text())
    finally:
        low.robosuite_env.close()


def readable(body):
    """Keep instructions verbatim, indent the handoff JSON, identify the PNG by digest."""
    data = deepcopy(body)
    messages = data.pop("messages")
    lines = [json.dumps(data, sort_keys=True, indent=2)]
    images = []
    for msg in messages:
        lines.append(f"[{msg['role']}]")
        for part in msg["content"] if isinstance(msg["content"], list) else [msg["content"]]:
            if isinstance(part, str):
                lines.append(part)
            elif part["type"] == "image_url":
                header, encoded = part["image_url"]["url"].split(",", 1)
                assert header == "data:image/png;base64"
                png = base64.b64decode(encoded, validate=True)
                images.append(png)
                lines.append(f"[camera PNG sha256 {hashlib.sha256(png).hexdigest()}]")
            else:
                for line in part["text"].split("\n"):
                    lines.append(json.dumps(json.loads(line), indent=2) if line.startswith(
                        '{"previous_program":') else line)
    return "\n".join(lines).splitlines(keepends=True), images


def write_side_by_side(output, native_lines, replan_lines):
    table = HtmlDiff(wrapcolumn=68).make_file(
        native_lines, replan_lines, "Native CaP-X feedback", "Supervisor Replan"
    )
    (output / "requests-side-by-side.html").write_text(table, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    saved = json.loads((ARCHIVE / "stale-1.json").read_text())["match"]
    supervisor_base, replan, supervisor_log = supervisor_request()
    native_base, native, native_log = native_request(saved, output)
    assert supervisor_log == native_log
    event = native_log["cube_disturbance"]
    assert event["status"] == "applied" and np.isclose(np.linalg.norm(event["actual_delta_xy_m"]), 0.06)
    assert supervisor_base == native_base
    ref, native_images = readable(native)
    changed, replan_images = readable(replan)
    assert len(native_images) == 1 and native_images == replan_images
    for text in ("".join(ref), "".join(changed)):
        for field in ("cube_disturbance", "disturbance_seed", "scheduled_time_s", "experiment_log",
                      "before_xyz_m", "after_xyz_m", "requested_delta_xy_m", "actual_delta_xy_m"):
            assert field not in text, f"Evaluator field leaked into request: {field}"
        for field in ("actual_delta_xy_m", "requested_delta_xy_m", "before_xyz_m", "after_xyz_m"):
            assert all(str(x) not in text for x in event[field]), f"Exact coordinates leaked: {field}"
    for key in ("model", "temperature", "max_tokens"):
        assert native[key] == replan[key]
    save(output / "native.json", native)
    save(output / "replan.json", replan)
    save(output / "experiment-log.json", native_log)
    write_side_by_side(output, ref, changed)
    (output / "request.diff").write_text("".join(unified_diff(ref, changed, "native", "replan")))
    (output / "checkpoint.png").write_bytes(native_images[0])
    print("Matched checkpoint", saved["step"], saved["state"],
          "PNG", hashlib.sha256(native_images[0]).hexdigest())


if __name__ == "__main__":
    main()
