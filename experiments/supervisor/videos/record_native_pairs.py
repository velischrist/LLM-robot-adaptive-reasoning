"""Film the 32 archived native-pilot programs in their original execution order."""

import json
from pathlib import Path
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.supervisor import native_pilot, pilot
from experiments.supervisor.gemini import replacement_planner


ROOT = Path(__file__).resolve().parents[1] / "native_results"
VIDEOS = ROOT / "videos"
FPS = 10
LABEL = {"quick_fix": "Quick Fix", "replan": "Native CaP-X Replan"}
CASE = {"stale": "Shifted placement", "missed": "Missed grasp"}


def film(env, case, seed, rep, action):
    key = f"{case}-{seed}-{action}-{rep}"
    original = json.loads((ROOT / "outcomes" / f"{key}.json").read_text())
    assert (ROOT / "generations" / f"{key}.json").is_file()
    low = env.low_level_env
    step = low._do_robosuite_step
    setup = pilot.setup
    frames = []
    boundary = None

    def start(*args):
        state = setup(*args)
        frames.append(env.render().copy())
        return state

    def record_step(*args):
        result = step(*args)
        if frames and (low._sim_step_count + 1) % 3 == 0:
            frames.append(env.render().copy())
        return result

    def planner_at_checkpoint(e):
        plan = replacement_planner(e)

        def capture(*args):
            nonlocal boundary
            boundary = len(frames)
            frames.append(env.render().copy())
            return plan(*args)

        return capture

    with patch.object(pilot, "setup", start), patch.object(low, "_do_robosuite_step", record_step), \
            patch.object(native_pilot, "replacement_planner", planner_at_checkpoint), \
            patch.object(native_pilot, "POST", side_effect=AssertionError("Offline replay")):
        row = native_pilot.branch(env, ROOT, case, seed, rep, action, verify=False)
    assert boundary is not None
    assert all(original[k] == row[k] for k in ("state", "response_ids", "inference_s"))
    frames.append(env.render().copy())
    return frames, boundary, dict(action=action, response_id=row["response_ids"][0],
                                  checkpoint_state=row["state"], filmed_status=row["status"],
                                  original_status=original["status"], model_s=original["inference_s"],
                                  total_s=original["remaining_s"])


def write_pair(case, seed, rep, pair):
    quick, native = [pair[a] for a in native_pilot.ACTIONS]
    boundary = quick[1]
    assert boundary == native[1] and np.array_equal(quick[0][boundary], native[0][boundary])
    output = VIDEOS / f"{case}-{seed}-attempt-{rep+1}.mp4"
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
    finish = max(len(p[0]) for p in (quick, native))
    timeline = [*range(boundary), *([boundary] * 15), *range(boundary+1, finish), *([finish-1] * 14)]
    with imageio.get_writer(output, fps=FPS, codec="libx264", quality=7,
                            ffmpeg_params=["-movflags", "+faststart"]) as writer:
        for i in timeline:
            canvas = Image.new("RGB", (1024, 624), "#17232e")
            draw = ImageDraw.Draw(canvas)
            for x, (frames, _, info) in zip((0, 512), (quick, native)):
                canvas.paste(Image.fromarray(frames[min(i, len(frames)-1)]), (x, 38))
                draw.text((x+12, 6), LABEL[info["action"]], font=title, fill="white")
                if i < boundary:
                    caption = "Shared approach, grasp and lift"
                elif i == boundary:
                    caption = f"Decision after lift  |  model wait {info['model_s']:.1f} s"
                elif i < len(frames)-1:
                    caption = "Executing the saved program"
                else:
                    caption = ("Stack complete" if info["filmed_status"] == "success" else "Stack unfinished")
                    caption += f"  |  original trial {info['total_s']:.1f} s"
                draw.text((x+12, 554), caption, font=font, fill="white")
            draw.text((12, 588), f"{CASE[case]}   /   Layout {seed}   /   Attempt {rep+1}"
                      "     ·     Simulator replay, model waits skipped", font=font, fill="#b9d1df")
            writer.append_data(np.asarray(canvas))
    return dict(file=output.name, case=case, layout=seed, attempt=rep+1,
                checkpoint_s=boundary/FPS, duration_s=len(timeline)/FPS,
                arms=[p[2] for p in (quick, native)])


def main():
    VIDEOS.mkdir(exist_ok=True)
    records = []
    for ci, case in enumerate(native_pilot.CASES):
        for seed in native_pilot.SEEDS:
            env = pilot.environment(case, seed)
            try:
                for rep in range(2):
                    actions = native_pilot.ACTIONS
                    order = actions if (ci + seed + rep) % 2 else reversed(actions)
                    pair = {a: film(env, case, seed, rep, a) for a in order}
                    item = write_pair(case, seed, rep, pair)
                    records.append(item)
                    pilot.save(VIDEOS / "replays.json", records)
                    print(item["file"], [(a["original_status"], a["filmed_status"]) for a in item["arms"]],
                          flush=True)
            finally:
                env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    main()
