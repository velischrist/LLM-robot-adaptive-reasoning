"""Film the archived Step 5 Quick Fix and Replan pair after the shared lift."""

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.supervisor.action_pilot import arm
from experiments.supervisor.gemini import action_program
from experiments.supervisor.pilot import digest, environment
from experiments.supervisor.pilot_live import check_program


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "action_results"


def replay(action):
    env = environment("stale", 1, archived_prompt=True)
    sample = json.loads((RESULTS / "generations" / f"stale-1-0-{action}.json").read_text())
    def saved(selected, messages, _):
        assert selected == action and digest(messages) == sample["prompt_hash"]
        env.enable_video_capture(True, clear=True)
        code = action_program(action, sample["program"])
        check_program(code)
        return code, sample["seconds"], sample["response_id"]
    try:
        row = arm(env, "stale", 1, action, saved)
        original = next(r for r in json.loads((RESULTS / "stale-1.json").read_text())
                        if r["repeat"] == 0 and r["action"] == action)
        assert all(row[k] == original[k] for k in ("status", "state", "response_ids"))
        print(action, row["status"])
        return [*env.get_video_frames(), env.render()]
    finally:
        env.low_level_env.robosuite_env.close()


def main():
    quick, replan = replay("quick_fix"), replay("replan")
    assert np.array_equal(quick[0], replan[0])
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    with imageio.get_writer(HERE / "shifted-placement-pair.mp4", fps=8, codec="libx264",
                            ffmpeg_params=["-movflags", "+faststart"]) as writer:
        for i in range(-8, max(len(quick), len(replan)) + 16):
            canvas = Image.new("RGB", (1024, 592), "#18212a")
            draw = ImageDraw.Draw(canvas)
            for x, frames, name, outcome in [
                (0, quick, "Quick Fix", "Red released on green. Stack successful."),
                (512, replan, "Replan", "No grasp candidates for the held red cube.")]:
                canvas.paste(Image.fromarray(frames[min(max(i, 0), len(frames)-1)]), (x, 0))
                draw.text((x+12, 520), name + "  |  saved Step 5 program", font=font)
                caption = outcome if i >= len(frames)-1 else "Checkpoint after lift" if i <= 0 else "Placing red"
                draw.text((x+12, 552), caption, font=font)
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    main()
