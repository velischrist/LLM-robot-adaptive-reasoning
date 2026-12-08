"""Intercept three real planner requests at training layout 13's saved missed lift."""

import base64
from functools import wraps
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import requests

from . import collect
from .checkpoint import physics_state
from .compare_requests import capture_request
from .hook import resolved_call
from .opportunity_pilot import replay_perception
from .pilot import digest, environment, save, task_config_path
from .targeted import OUT as BANK
from .trajectory import Plan, record_episode


OUT = Path(__file__).with_name("feedback_checkpoint")
BASE = "stale-13-rule"
INDEX = 4


class Captured(Exception):
    pass


def supervisor(action, parent):
    body = {}
    def offline(name, url, **kwargs):
        payload = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        if name != "initial-13":
            body.update(payload)
            raise Captured
        signature = digest(payload)
        assert signature == parent["tape"]["turns"][0]["request"]
        item = json.loads((BANK / "generations" / f"{name}-{signature}.json").read_text())
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(item["reply"]).encode()
        return response, item

    with TemporaryDirectory() as temp:
        work = Path(temp)
        save(work / (BASE + ".json"), parent)
        with patch.object(collect, "transport", offline):
            try:
                collect.collect("stale", 13, "rule", 0, (INDEX, action), output=work)
            except Captured:
                tape = json.loads((work / f"{BASE}-d{INDEX}-{action}-tape.json").read_text())
                last = tape["decisions"][-1]
                assert len(tape["decisions"]) == INDEX + 1 and last["action"] == action
                assert last["state"] == parent["tape"]["decisions"][INDEX]["state"]
                assert last["z"] == parent["tape"]["decisions"][INDEX]["z"]
                return body
    raise RuntimeError("Checkpoint did not request planning")


def native(parent):
    from capx.envs import trial
    from capx.envs.launch import LaunchArgs
    from capx.utils.launch_utils import _load_config

    target = parent["tape"]["decisions"][INDEX]
    original = parent["trace"]["plans"][0]["program"]
    prefix, final_open = original.rsplit("\n", 1)
    assert final_open == "open_gripper()"
    env = environment("stale", 13)
    low, api = env.low_level_env, env._apis["FrankaControlApi"]
    low.robosuite_env.rng.bit_generator.state = np.random.PCG64(13).state
    api.cfg = None
    samples = iter(parent["tape"]["perception"])
    def recorded(name, fn):
        @wraps(fn)
        def replay(*a, **kw):
            sample = next(samples)
            assert sample["name"] == name and sample["step"] == low._sim_step_count
            assert sample["arguments"] == resolved_call(name, fn, a, kw).arguments
            return replay_perception(low, sample)
        return replay

    query = trial._query_model
    body = {}
    def native_query(args, messages):
        if low._sim_step_count == 0:
            assert physics_state(low) == parent["start"]
            return {"content": prefix, "reasoning": None}
        assert low._sim_step_count == target["step"] and physics_state(low) == target["state"]
        body.update(capture_request(lambda: query(args, messages)))
        raise Captured

    try:
        with TemporaryDirectory() as temp:
            args = LaunchArgs(config_path=str(task_config_path("stale")), output_dir=temp, record_video=False)
            factory, config, _ = _load_config(args)
            config["output_dir"] = temp
            functions = {k: recorded(k, fn) if k in ("get_object_pose", "sample_grasp_pose") else fn
                         for k, fn in api.functions().items()}
            with patch.object(api, "functions", lambda: functions), patch.object(trial, "_query_model", native_query):
                try:
                    trial._run_single_trial(env, 13, args, config, factory["cfg"]["multi_turn_prompt"])
                except Captured:
                    return body
    finally:
        low.robosuite_env.close()
    raise RuntimeError("Native block did not request feedback")


def compare():
    OUT.mkdir(exist_ok=True)
    parent = json.loads((BANK / (BASE + ".json")).read_text())
    bodies = {"quick_fix": supervisor("quick_fix", parent), "replan": supervisor("replan", parent),
              "native": native(parent)}
    write_comparison(bodies, parent)


def write_comparison(bodies, parent):
    images, columns = [], []
    labels = {"quick_fix": "Quick Fix", "replan": "Supervisor Replan", "native": "Native CaP-X feedback"}
    for key, body in bodies.items():
        save(OUT / (key + ".json"), body)
        parts = [json.dumps({k:v for k,v in body.items() if k != "messages"}, indent=2)]
        found = []
        for msg in body["messages"]:
            parts.append("[" + msg["role"] + "]")
            for part in msg["content"] if isinstance(msg["content"], list) else [msg["content"]]:
                if isinstance(part, str):
                    parts.append(part)
                elif part["type"] == "image_url":
                    found.append(base64.b64decode(part["image_url"]["url"].split(",", 1)[1], validate=True))
                    parts.append("[Current camera image shown above]")
                else:
                    parts.append(part["text"])
        assert len(found) == 1
        images.extend(found)
        assert "Included below is an image of the initial state" not in "\n".join(parts)
        assert all(field not in "\n".join(parts) for field in ("actual_delta_xy_m", "requested_delta_xy_m",
                                                               "physics_sha256", "terminal_success"))
        columns.append(f'<section><h2>{labels[key]}</h2><a href="{key}.json">Exact JSON request</a>'
                       f'<pre>{escape(chr(10).join(parts))}</pre></section>')
    assert images[0] == images[1] == images[2]
    handoff = bodies["quick_fix"]["messages"][-1]["content"][0]["text"]
    quick = json.loads(handoff[handoff.index("\n{") + 1:])
    console = quick["current_block_console"]
    assert quick["cancelled_call"]["name"] == "open_gripper" and console["stdout"].strip()
    line = console["interrupted_line"]
    assert quick["previous_program"].splitlines()[line-1].strip() == "open_gripper()"
    native_text, replan_text = (json.dumps(bodies[k]["messages"]) for k in ("native", "replan"))
    assert f"Supervisor interrupted line {line}" in replan_text and "Supervisor interrupted line" not in native_text
    assert all(console["stdout"] in "\n".join(p.get("text", "") for m in bodies[k]["messages"]
               for p in (m["content"] if isinstance(m["content"], list) else [])) for k in ("native", "replan"))
    (OUT / "camera.png").write_bytes(images[0])
    state = parent["tape"]["decisions"][INDEX]
    save(OUT / "verification.json", dict(seed=13, decision=INDEX, simulator_step=state["step"],
         physics_sha256=state["state"], camera_png_sha256=sha256(images[0]).hexdigest(),
         interrupted_line=line, stdout=console["stdout"], stderr=console["stderr"],
         request_sha256={k:digest(v) for k,v in bodies.items()}, new_model_calls=0))
    (OUT / "index.html").write_text("""<!doctype html><meta charset="utf-8"><title>One missed lift, three requests</title>
<style>body{font:16px system-ui;margin:2rem;color:#17252e}main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}
table{border-collapse:collapse}th,td{text-align:left;vertical-align:top;padding:.6rem;border-bottom:1px solid #bbb}
section{padding:1rem;background:#f3f5f6}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}img{width:260px;max-width:100%}
@media(max-width:850px){main{grid-template-columns:1fr}}</style><h1>One missed lift, three requests</h1>
<p>Shifted layout 13, decision 4. The gripper is about to open. Each request contains this same current image once.
The native block ends immediately before the final open call. The supervisor interrupts the full program at that call.</p>
<img src="camera.png" alt="Current camera view at the missed lift">
<table><thead><tr><th>At the checkpoint</th><th>Quick Fix</th><th>Supervisor Replan</th><th>Native feedback</th></tr></thead>
<tbody><tr><th>Shared evidence</th><td colspan="3">Same task and tool instructions, current camera PNG and printed grasp and cube measurements.</td></tr>
<tr><th>Program</th><td>Full interrupted source</td><td>Full interrupted source</td><td>Prefix ending before the final open</td></tr>
<tr><th>Current block</th><td>stdout, empty stderr, line 28 and cancelled call with arguments</td>
<td>stdout and an interruption notice in stderr naming line 28 and open_gripper</td><td>stdout, empty stderr, normal block exit</td></tr>
<tr><th>Additional state</th><td>Motion history, gripper pose and opening, camera-derived cube estimates and changes</td>
<td colspan="2">Native visual feedback message</td></tr><tr><th>Expected reply</th><td>Executable local repair, low effort</td>
<td colspan="2">FINISH or REGENERATE with code, native model settings</td></tr></tbody></table>
<p>Message order and text are preserved below.
The exact requests include the encoded image. <a href="verification.json">Verification record</a></p><main>"""
                                  + "".join(columns) + "</main>")


def verify_automatic_finish():
    """Replay a real native FINISH after open_gripper, with no home motion."""
    from .gemini import replacement_planner
    from .opportunity_pilot import ROOT

    episode = json.loads((ROOT / "ordinary-7.json").read_text())
    generation = episode["generations"][1]
    reply_path = ROOT / "generations" / f"{generation['key']}-{generation['sha256']}.json"
    reply = json.loads(reply_path.read_text())["reply"]
    assert reply["choices"][0]["message"]["content"].strip() == "FINISH"
    env = environment("ordinary", 7)
    low, api = env.low_level_env, env._apis["FrankaControlApi"]
    try:
        low.robosuite_env.rng.bit_generator.state = np.random.PCG64(7).state
        api.cfg = None
        env.reset(options={"trial": 7}, seed=7)
        assert physics_state(low) == episode["start"]
        initial_xyz = low.get_observation()["robot_cartesian_pos"][:3].copy()
        samples = iter(x for x in episode["tools"] if "result" in x)
        def replay(name, fn):
            @wraps(fn)
            def tool(*a, **kw):
                sample = next(samples)
                assert name == sample["name"] and sample["step"] == low._sim_step_count
                assert resolved_call(name, fn, a, kw).arguments == sample["arguments"]
                return replay_perception(low, sample)
            return tool
        functions = {k: replay(k, fn) if k in ("get_object_pose", "sample_grasp_pose") else fn
                     for k, fn in api.functions().items()}
        requests_seen = []
        def finish_response(url, **kwargs):
            body = json.loads(kwargs["data"])
            requests_seen.append(digest(body))
            images = [p for m in body["messages"] if isinstance(m["content"], list)
                      for p in m["content"] if p["type"] == "image_url"]
            assert len(images) == 1
            # Exercise the FINISH branch without querying a model. Separately
            # report what the real model returned in the original native run.
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps({"choices": [{"message": {"content": "FINISH"}}]}).encode()
            return response
        plan = replacement_planner(env)
        distance = []
        def feedback(action, cp, view):
            assert action == "replan" and cp.pending is None and cp.exit_reason == "program ended"
            assert cp.history[-1][0].name == "open_gripper" and low.task_completed()
            xyz = low.get_observation()["robot_cartesian_pos"][:3]
            distance.append(float(np.linalg.norm(xyz-initial_xyz) * 100))
            with patch("requests.post", side_effect=finish_response):
                return plan(action, cp, view)
        with patch.object(api, "functions", lambda: functions):
            trace = record_episode(env, lambda *_: Plan(episode["blocks"][0]["code"], "saved native program"),
                                   lambda _: "continue", feedback)
        assert trace["status"] == "planner_finished" and trace["success"]
        assert len(distance) == 1 and distance[0] > 10
        assert episode["blocks"][0]["task_completed"] and episode["success"]
        xyz = low.get_observation()["cube_poses"]
        for color, obj in (("red", "primary"), ("green", "secondary")):
            np.testing.assert_allclose(xyz[obj][:3], episode["blocks"][0]["final_xyz"][color], atol=1e-6)
        save(OUT / "automatic-finish.json", dict(episode="ordinary-7", final_motion="open_gripper",
             distance_from_reset_cm=distance[0], physically_stacked_at_feedback=True,
             archived_native_response="FINISH", archived_response_id=reply["id"],
             archived_native_request_sha256=generation["sha256"], replay_request_sha256=requests_seen[0],
             replay_response="offline FINISH control", archived_request_reproduced=requests_seen == [generation["sha256"]],
             final_physical_success=trace["success"], automatic_turns=1, new_model_calls=0))
    finally:
        low.robosuite_env.close()


if __name__ == "__main__":
    compare()
    verify_automatic_finish()
