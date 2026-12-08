"""Film archived interventions, validating their planner tape, actions and final physics."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import binary_comparison as batch
from ..final_qmdp import ROOT, read
from ..sequential_study import StudyArm

EARLIER = ROOT.with_name("third_carry_results")
CASES = [(ROOT,"ordinary",700,"aligned"),(ROOT,"stale",701,"aligned"),
         (EARLIER,"stale",238,"learner"),
         *((ROOT,"stale",s,"refit") for s in (801,804,805))]
FPS = 12


def film(bank,case,seed,arm):
    key=f"{case}-{seed}-{arm}"
    saved=read(bank/f"{key}.json")
    decisions=saved["decisions"]
    replan=next((i for i,d in enumerate(decisions) if d["choice"]=="replan"),None)
    mark=replan
    if arm=="continue":
        other=read(bank/f"{case}-{seed}-learner.json")
        mark=next(i for i,d in enumerate(other["decisions"]) if d["choice"]=="replan")
    destination=bank/"videos"
    destination.mkdir(exist_ok=True)
    output=destination/f"{key}.mp4"
    class Replay(StudyArm):
        output=bank
        four_fields=(bank==ROOT)
        explain_interruption=saved.get("early_planner_prompt")=="supervisor_reassessment"
        strict_tape=True

    fork=Replay(case,seed,arm,arm)
    def archived_action(z):
        d=decisions[len(fork.credits)-1]
        assert z["pending"]==d["observation"]["pending"]
        return d["choice"]
    fork.public_policy=archived_action
    recorder=batch.record_episode
    title=f"{'Ordinary' if case=='ordinary' else 'Shifted'} layout {seed}  |  {'Continue' if arm=='continue' else 'Early Replan'}"
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    def record(env,initial,policy,planner,**options):
        low=env.low_level_env
        caption="Initial CaP-X program"
        def paint(count=1):
            frame=Image.fromarray(np.ascontiguousarray(env.render())).convert("RGB")
            width=max(frame.width,460)
            canvas=Image.new("RGB",(width,frame.height+58),(21,27,34))
            canvas.paste(frame,((width-frame.width)//2,0))
            draw=ImageDraw.Draw(canvas)
            draw.text((10,frame.height+4),title,font=font,fill="white")
            draw.text((10,frame.height+30),caption,font=font,fill=(255,217,120))
            for _ in range(count):
                writer.append_data(np.asarray(canvas))
        original_step=low._do_robosuite_step
        def step(action):
            original_step(action)
            if low._sim_step_count%3==0:
                paint()
        decision_number=0
        def decide(z):
            nonlocal caption,decision_number
            choice=policy(z)
            caption=f"Next action: {z['pending']['tool']}()"
            if decision_number==mark:
                caption=("Supervisor interrupts before " if choice=="replan" else "Continue at matched fork: ")+z["pending"]["tool"]+"()"
                paint(18)
            decision_number+=1
            return choice
        def plan(action,checkpoint,view):
            nonlocal caption
            result=planner(action,checkpoint,view)
            caption=("Early Replan" if checkpoint.pending is not None else "Automatic feedback")+"  |  "+("REGENERATE" if result.program is not None else "FINISH")
            if seed==238 and checkpoint.pending is not None and result.program is None:
                caption="Untagged code: CaP-X parsed FINISH"
            paint(12)
            return result
        with patch.object(low,"_do_robosuite_step",step):
            paint(8)
            trace=recorder(env,initial,decide,plan,**options)
            caption="Final result: "+("physical stack complete" if trace["success"] else "stack incomplete")
            paint(20)
        return trace

    with TemporaryDirectory() as temp:
        fork.output=Path(temp)
        part=output.with_suffix(".partial.mp4")
        with imageio.get_writer(str(part),fps=FPS,codec="libx264",macro_block_size=2,ffmpeg_params=["-movflags","+faststart"]) as writer, patch.object(batch,"record_episode",record):
            batch.episode(case,seed,arm,0,fork=fork,archive=bank)
        replay=read(fork.output/f"{key}.json")
        for field in ("success","status","turns","final_state","start","initial_id","carries"):
            assert replay[field]==saved[field],(key,field)
        assert [d["choice"] for d in replay["decisions"]]==[d["choice"] for d in decisions]
        part.replace(output)
    print("VERIFIED VIDEO",output,flush=True)


if __name__=="__main__":
    import sys
    requested=set(map(int,sys.argv[1:]))
    for args in CASES:
        if not requested or args[2] in requested:
            film(*args)
