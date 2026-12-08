"""Fresh paired training and prospective evaluation of the two frozen QMDP policies."""
import fcntl
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from . import binary_comparison as batch
from .four_fields import Fields, FourFieldPolicy, carry_symbol
from .four_field_study import FACTORS, OUT, PRIMARY, observations, training
from .opportunity_pilot import StudyBudget
from .pilot import save
from .run_expanded import cases
from .sequential_study import StudyArm
from .transport_learning import fit, training_path

ROOT = Path(__file__).with_name("final_qmdp_results")
ORIGINAL = OUT/"four-models.json"
LIMIT = 120
TRAIN_LIMIT = 60
MARGIN = .025
CUTOFF = datetime(2026,12,8,0,10,tzinfo=timezone.utc)
TRAIN_CUTOFF = datetime(2026,12,7,22,10,tzinfo=timezone.utc)


def completed(case,seed,arm):
    return ROOT/f"{case}-{seed}-{arm}.json"


def read(path):
    return json.loads(path.read_text())


def reservations():
    return sum(1 for _ in (ROOT/"generations").glob("*.json"))


def eligible(row):
    events={}
    for j,c in enumerate(row["carries"],1):
        idx=c["index"]
        fields=Fields(**row["decisions"][idx]["observation"]["four_fields"])
        if j==1 and fields.values()==("move","close_ok","unknown","aims_at_old"):
            events["old_target"]=idx
        if j>=3 and fields.target_agreement=="consistent":
            exact=fields.previous_action=="observe_ok" and fields.red_state=="likely_held"
            if "aligned" not in events or (exact and not events["exact"]):
                events.update(aligned=idx,exact=exact)
    return events


class Arm(StudyArm):
    output=ROOT
    four_fields=True
    strict_tape=True

    def finish(self,row,trace,tape,credit):
        super().finish(row,trace,tape,credit)
        row["early_planner_prompt"]="supervisor_reassessment" if self.explain_interruption else "original_notice"


def controller(model=None,index=None):
    if model is not None:
        return FourFieldPolicy(model,"qmdp",margin=MARGIN)
    i=-1
    def choose(_):
        nonlocal i
        i+=1
        return "replan" if i==index else "continue"
    return choose


def run(case,seed,arm,limit,*,model=None,index=None,candidates=()):
    if completed(case,seed,arm).exists():
        return
    if datetime.now(timezone.utc)>=CUTOFF:
        raise StudyBudget("Wall-clock collection cutoff")
    fork=None
    if arm!="native":
        reference="native"
        longest=-1
        for other in candidates:
            path=completed(case,seed,other)
            if not path.exists():
                continue
            rows=read(path)["decisions"]
            policy=controller(model,index)
            first_diff=next((i for i,d in enumerate(rows) if policy(d["observation"])!=d["choice"]),len(rows))
            if first_diff>longest:
                reference,longest=other,first_diff
            if first_diff==len(rows):
                reference=other
                break
        fork=Arm(case,seed,arm,reference)
        fork.explain_interruption=completed(case,seed,arm).stem not in read(ROOT/"prompt-switch.json")["original_forks"]
        fork.public_policy=controller(model,index)
    batch.episode(case,seed,arm,limit,archive=ROOT,fork=fork)


def check_pair(left,right,kind):
    index=eligible(left)[kind]
    assert (left["start"],left["initial_id"])==(right["start"],right["initial_id"])
    assert [i for i,d in enumerate(right["decisions"]) if d["choice"]=="replan"]==[index]
    lc=[c for c in left["carries"] if c["index"]<=index]
    rc=[c for c in right["carries"] if c["index"]<=index]
    assert lc==rc and lc[-1]["index"]==index
    for a,b in zip(left["decisions"][:index+1],right["decisions"][:index+1],strict=True):
        assert a["observation"]["four_fields"]==b["observation"]["four_fields"]
    return dict(seed=left["seed"],case=left["case"],kind=kind,carry=len(lc),index=index,
                fields=left["decisions"][index]["observation"]["four_fields"],
                prompt=right.get("early_planner_prompt","original_notice"),
                program_sha256=sha256(left["initial_program"].encode()).hexdigest(),
                stacks=[r["success"] for r in (left,right)],
                remaining_seconds=[sum(d["charged_s"] for d in r["decisions"][index:]) for r in (left,right)])


def coverage():
    pairs=[]
    for kind in ("old_target","aligned"):
        for path in sorted(ROOT.glob(f"*-{kind}.json")):
            right=read(path)
            pairs.append(check_pair(read(completed(right["case"],right["seed"],"continue")),right,kind))
    return pairs


def new_training_path(path,skip,base):
    row=read(path)
    seed,seq,end,_,_=training_path(row,skip,base)
    public=[Fields(**row["decisions"][c["index"]]["observation"]["four_fields"]) for c in row["carries"]]
    replay=observations(path,row)
    # Live dispatch resolves tool ordering directly, and takes precedence over reconstruction.
    if public!=replay:
        print("FIELD RECONSTRUCTION DIFFERENCE",path.name,[(i,a,b) for i,(a,b) in enumerate(zip(public,replay)) if a!=b],flush=True)
    return seed,[(carry_symbol(f),a,t) for f,(_,a,t) in zip(public,seq,strict=True)],end,skip,base


def train_and_freeze():
    path=ROOT/"freeze.json"
    old=read(ORIGINAL)[str(PRIMARY[:3])]
    if path.exists():
        frozen=read(path)
        assert frozen["protocol_sha256"]==sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()
        assert frozen["old_sha256"]==sha256(ORIGINAL.read_bytes()).hexdigest()
        return old,frozen["model"]
    try:
        for seed in range(700,716):
            for case in ("stale","ordinary"):
                pairs=coverage()
                groups={k:{p["seed"] for p in pairs if p["kind"]==k} for k in ("old_target","aligned")}
                if all(len(x)>=2 for x in groups.values()) or datetime.now(timezone.utc)>=TRAIN_CUTOFF:
                    raise StudyBudget("Training target or time reached")
                if case=="ordinary" and len(groups["aligned"])>=2:
                    continue
                run(case,seed,"native",TRAIN_LIMIT)
                run(case,seed,"continue",TRAIN_LIMIT)
                events=eligible(read(completed(case,seed,"continue")))
                for kind,seeds in groups.items():
                    if kind in events and len(seeds)<2 and seed not in seeds:
                        run(case,seed,kind,TRAIN_LIMIT,index=events[kind],candidates=("continue",))
    except StudyBudget as ex:
        print("TRAINING CLOSED",ex,flush=True)
    pairs=coverage()
    original,_=training()
    paths=original["four"].copy()
    new_files=[]
    for p in sorted(ROOT.glob("*-continue.json")):
        row=read(p)
        if 700<=row["seed"]<716 and row["carries"]:
            paths.append(new_training_path(p,0,True))
            new_files.append(p.name)
    for pair in pairs:
        p=completed(pair["case"],pair["seed"],pair["kind"])
        paths.append(new_training_path(p,pair["carry"]-1,False))
        new_files.append(p.name)
    model=fit(paths,.1,factors=FACTORS)
    meta=dict(protocol_sha256=sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest(),
              old_sha256=sha256(ORIGINAL.read_bytes()).hexdigest(),pairs=pairs,new_files=new_files,
              paths=len(paths),transitions=sum(len(r[1])-r[3] for r in paths),train_seeds=sorted({r[0] for r in paths}),
              submissions=reservations(),model=model)
    save(path,meta)
    print("FROZEN",len(pairs),len(paths),meta["transitions"],reservations(),flush=True)
    return old,model


def main():
    with (ROOT/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old,new=train_and_freeze()
        try:
            for seed in range(800,808):
                for case in cases(seed):
                    run(case,seed,"native",LIMIT)
                    run(case,seed,"continue",LIMIT)
                    order=[("frozen",old),("refit",new)]
                    if (seed+int(case=="stale"))%2:
                        order.reverse()
                    for i,(arm,model) in enumerate(order):
                        others=("continue",) if i==0 else ("continue",order[0][0])
                        run(case,seed,arm,LIMIT,model=model,candidates=others)
        except StudyBudget as ex:
            print("TEST CLOSED",ex,flush=True)
        print("FINISHED",reservations(),flush=True)


if __name__=="__main__":
    main()
