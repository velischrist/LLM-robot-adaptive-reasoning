"""Film saved Step 6 episodes using hash-matched, file-only planner replies."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from .. import collect
from ..pilot import digest
from ..targeted import OUT


def film(case, seed, fork, title, *, bank_dir=OUT, parents=OUT, repeat=None):
    base = f"{case}-{seed}-rule"
    key = base + (f"-d{fork[0]}-{fork[1]}" if fork else "")
    if repeat is not None:
        key += f"-r{repeat}"
    saved = json.loads((bank_dir / (key + ".json")).read_text())
    source = collect.record_episode
    requests_seen = []

    def offline_reply(name, url, **kwargs):
        body = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        signature = digest(body)
        directory = parents if kwargs["directory"] == parents else bank_dir
        bank = directory / "generations" / f"{name}-{signature}.json"
        item = json.loads(bank.read_text())
        assert item["sha256"] == signature
        layout = []
        for message in body["messages"]:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            layout.append([hashlib.sha256(p["image_url"]["url"].encode()).hexdigest()[:16]
                           if p["type"] == "image_url" else p["text"][:70] for p in content])
        requests_seen.append((name, body.get("reasoning_effort"), layout))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(item["reply"]).encode()
        return response, item

    destination = bank_dir / "videos"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copy(bank_dir / (key + "-tape.json"), work)
        output = destination / (key + ".mp4")
        partial = output.with_suffix(".partial.mp4")

        def record(env, initial, policy, planner, **kwargs):
            low = env.low_level_env
            caption = "Native initial program"
            decision = 0
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)

            def paint(repeat=1):
                frame = Image.fromarray(np.ascontiguousarray(env.render()))
                canvas = Image.new("RGB", (frame.width, frame.height + 64), (20, 27, 34))
                canvas.paste(frame, (0, 0))
                drawing = ImageDraw.Draw(canvas)
                drawing.text((12, frame.height + 5), title, font=font, fill="white")
                drawing.text((12, frame.height + 32), caption, font=font, fill=(245, 214, 119))
                pixels = np.asarray(canvas)
                for _ in range(repeat):
                    writer.append_data(pixels)

            simulation_step = low._do_robosuite_step

            def step_and_capture(action):
                simulation_step(action)
                if low._sim_step_count % 3 == 0:
                    paint()

            def decide(z):
                nonlocal caption, decision
                action = policy(z)
                caption = action.replace("_", " ").title() + " before " + z["pending"]["tool"] + "()"
                if fork and decision == fork[0]:
                    caption = "Matched checkpoint | " + caption
                    paint(24)
                elif action != "continue":
                    paint(14)
                decision += 1
                return action

            def planning(action, checkpoint, view):
                nonlocal caption
                if checkpoint.pending is None:
                    caption = "Program ended: automatic CaP-X feedback"
                paint(8)
                return planner(action, checkpoint, view)

            with patch.object(low, "_do_robosuite_step", step_and_capture):
                paint(12)
                trace = source(env, initial, decide, planning, **kwargs)
                caption = "Final result: " + ("stacked" if trace["success"] else "stack incomplete")
                paint(22)
            return trace

        with imageio.get_writer(str(partial), fps=12, codec="libx264", macro_block_size=2,
                                ffmpeg_params=["-movflags", "+faststart"]) as writer, \
                patch.object(collect, "record_episode", record), patch.object(collect, "transport", offline_reply):
            collect.collect(case, seed, "rule", 0, fork, output=work, parent_directory=parents, repeat=repeat)
        replay = json.loads((work / (key + ".json")).read_text())
        assert replay["tape"] == saved["tape"]
        assert all(replay["trace"][k] == saved["trace"][k] for k in ("success", "status"))
        partial.replace(output)
        print("VERIFIED", key, json.dumps(requests_seen), flush=True)


if __name__ == "__main__":
    film("stale", 13, None, "Missed lift | Quick Fix")
    film("stale", 13, (4, "replan"), "Missed lift | Native Replan")
    film("missed", 15, None, "Reverse stack | Release and retreat")
    film("missed", 14, (9, "quick_fix"), "Off-center release | Quick Fix")
