"""Three revised-prompt draws on the exact archived shifted-238 intervention."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from . import binary_comparison as batch
from .gemini import SUPERVISOR_REASSESSMENT
from .pilot import digest, save
from .sequential_study import StudyArm

SOURCE = Path(__file__).with_name("third_carry_results")
OUT = Path(__file__).with_name("prompt_238_results")
LIMIT = 3


class EndOfBlock(BaseException):
    """Stop when native feedback is due, before submitting another request."""


class Intervention(StudyArm):
    output = SOURCE
    explain_interruption = True
    strict_tape = True

    def decide(self,z,low,tape,counts,credit):
        self.low = low
        return super().decide(z,low,tape,counts,credit)


def original_signature(body):
    old=deepcopy(body)
    replacements=0
    prefix=SUPERVISOR_REASSESSMENT+"\n\n"
    for m in old["messages"]:
        if isinstance(m["content"],str):
            replacements+=m["content"].count(prefix)
            m["content"]=m["content"].replace(prefix,"")
        else:
            for part in m["content"]:
                if part["type"]=="text":
                    replacements+=part["text"].count(prefix)
                    part["text"]=part["text"].replace(prefix,"")
    assert replacements==1
    return digest(old)


def run(draw,source):
    from capx.utils.launch_utils import _parse_multi_turn_decision
    arm=f"revised-{draw}"
    result_file=OUT/f"draw-{draw}.json"
    if result_file.exists():
        return
    fork=Intervention("stale",238,arm,"continue")
    fork.output=OUT
    (index,)=[i for i,d in enumerate(source["decisions"]) if d["choice"]=="replan"]
    fork.public_policy=lambda z:"replan" if len(fork.credits)-1==index else "continue"
    reference=next(t for t in source["turns"] if t["stage"]=="supervisor")
    original_planner=batch.replacement_planner
    original_transport=batch.transport
    result=dict(draw=draw,seed=238,case="stale",original_sha256=reference["request"],decision=index+1)
    def checked(key,url,**kwargs):
        if kwargs["directory"]==SOURCE:
            return original_transport(key,url,**dict(kwargs,allow_submit=False,limit=0))
        assert kwargs["directory"]==OUT and key==f"stale-238-{arm}-turn-1"
        assert fork.carries==source["carries"]
        body=kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        assert original_signature(body)==reference["request"]
        response,item=original_transport(key,url,**dict(kwargs,limit=LIMIT))
        text=item["reply"]["choices"][0]["message"]["content"]
        decision,_=_parse_multi_turn_decision(text)
        result.update(revised_sha256=digest(body),response_id=item["reply"]["id"],
                      response_seconds=item["seconds"],raw_reply=text,parsed=decision,
                      first_line=text.strip().splitlines()[0] if text.strip() else "",
                      carry=fork.carries[0])
        return response,item
    def planner(env,**kwargs):
        native=original_planner(env,**kwargs)
        def step(action,checkpoint,view):
            if checkpoint.pending is None and "response_id" in result:
                block=view["native_block"]
                result.update(endpoint="next_native_feedback",stacked=bool(fork.low.task_completed()),
                              exit_reason=checkpoint.exit_reason,stdout=block["stdout"],stderr=block["stderr"],
                              executed_program=block["blocks"][-1],end_sim_step=fork.low._sim_step_count)
                raise EndOfBlock()
            return native(action,checkpoint,view)
        return step
    try:
        with patch.object(batch,"transport",checked), patch.object(batch,"replacement_planner",planner):
            batch.episode("stale",238,arm,LIMIT,archive=SOURCE,fork=fork)
    except EndOfBlock:
        pass
    else:
        row=batch.read(OUT/f"stale-238-{arm}.json")
        result.update(endpoint=row["status"],stacked=row["success"])
    assert "response_id" in result and "endpoint" in result
    save(result_file,result)
    print("SCORED",draw,result["first_line"],result["stacked"],result["endpoint"],flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    source=batch.read(SOURCE/"stale-238-learner.json")
    for draw in range(1,LIMIT+1):
        run(draw,source)
