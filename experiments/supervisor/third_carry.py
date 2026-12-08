"""Small paired training update and disjoint prospective evaluation."""
import fcntl
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from . import binary_comparison as batch
from .camera_rule import CameraRule
from .expanded_supervisor import ORIGINAL, ROOT as EXPANDED, read
from .offline_q_sweep import additional_training, archive, evaluate
from .opportunity_pilot import StudyBudget
from .pilot import save
from .run_expanded import cases
from .sequential_study import StudyArm, TransportObservation
from .transport_learning import T_REF, fit, load_training, training_path

ROOT = Path(__file__).with_name("third_carry_results")
KINDS = ("stale_target","third_aligned")
TRAIN_LIMIT = 24
TOTAL_LIMIT = 48


class Event:
    def __init__(self):
        self.camera = CameraRule()
        self.carry = TransportObservation()
        self.count = 0
        self.done = False

    def observe(self,z):
        if self.done:
            return None
        stale = self.camera(z) == "replan"
        symbol = self.carry.symbol(z)
        self.count += int(symbol is not None)
        if stale or (self.count == 3 and symbol == 0):
            self.done = True
            return KINDS[0] if stale else KINDS[1]
        return None


def first(row):
    event = Event()
    for i,d in enumerate(row["decisions"]):
        kind = event.observe(d["observation"])
        if kind:
            return i,kind
    return None,None


def controller(arm, frozen):
    if arm == "rule":
        return CameraRule()
    e = Event()
    def choose(z):
        kind = e.observe(z)
        if kind and (arm=="probe" or (arm=="learner" and frozen[kind]["action"]=="replan")):
            return "replan"
        return "continue"
    return choose


def run(case,seed,arm,limit,source=None,reference="native",frozen=None):
    if (ROOT/f"{case}-{seed}-{arm}.json").exists():
        return
    source = source or ROOT
    fork = None
    if arm!="native":
        class Arm(StudyArm):
            output = source
        fork = Arm(case,seed,arm,reference)
        fork.output = ROOT
        fork.public_policy = controller(arm,frozen)
    batch.episode(case,seed,arm,limit,archive=source,fork=fork)


def control_dir(seed):
    if seed<44:
        return ORIGINAL
    return EXPANDED if seed<52 else ROOT


def make_pair(left,right):
    i,kind = first(left)
    assert i is not None and [j for j,d in enumerate(right["decisions"]) if d["choice"]=="replan"] == [i]
    assert (left["start"],left["initial_id"]) == (right["start"],right["initial_id"])
    lc = next(c for c in left["carries"] if c["index"]==i)
    rc = next(c for c in right["carries"] if c["index"]==i)
    assert lc==rc
    durations=[sum(d["charged_s"] for d in row["decisions"][i:]) for row in (left,right)]
    gains=[int(row["success"])-.1*t/T_REF for row,t in zip((left,right),durations)]
    return dict(seed=left["seed"],case=left["case"],program=sha256(left["initial_program"].encode()).hexdigest(),
                kind=kind,decision=i+1,success=[left["success"],right["success"]],remaining_s=durations,
                returns=gains,advantage=gains[1]-gains[0])


def model(pairs):
    result={}
    for kind in KINDS:
        grouped={}
        for p in pairs:
            if p["kind"]==kind:
                grouped.setdefault(p["program"],[]).append(p["advantage"])
        values=[mean(x) for x in grouped.values()]
        avg=mean(values) if values else None
        action=len(values)>=3 and avg>.02 and sum(x>0 for x in values)>len(values)/2
        result[kind]=dict(programs=len(values),advantage=avg,action="replan" if action else "continue")
    return result


def reservations():
    return len(list((ROOT/"generations").glob("*.json")))


def training():
    path=ROOT/"freeze.json"
    if path.exists():
        return read(path)
    pairs=[]
    for p in read(EXPANDED/"freeze.json")["training_pairs"]:
        seed,case=p["seed"],p["case"]
        directory=control_dir(seed)
        left=read(directory/f"{case}-{seed}-continue.json")
        i,kind=first(left)
        if i is not None and i+1==p["decision"] and kind=="stale_target":
            arm="first" if seed<44 else "probe"
            pairs.append(make_pair(left,read(directory/f"{case}-{seed}-{arm}.json")))
    prior=model(pairs)
    candidates=[]
    for seed in range(40,52):
        for case in ("ordinary","stale"):
            row=read(control_dir(seed)/f"{case}-{seed}-continue.json")
            if first(row)[1]=="third_aligned":
                candidates.append((seed,case))
    ordered=[]
    for seed,case in candidates:
        if all(s!=seed for s,c in ordered):
            ordered.append((seed,case))
    ordered+= [item for item in candidates if item not in ordered]
    schedule=ordered[:2]+[(52,c) for c in cases(52)]+ordered[2:]
    history=[]
    try:
        for seed,case in schedule:
            source=control_dir(seed)
            if seed==52:
                run(case,seed,"native",TRAIN_LIMIT)
                run(case,seed,"continue",TRAIN_LIMIT)
            left=read(source/f"{case}-{seed}-continue.json")
            if first(left)[0] is None:
                continue
            run(case,seed,"probe",TRAIN_LIMIT,source,"continue")
            pairs.append(make_pair(left,read(ROOT/f"{case}-{seed}-probe.json")))
            history.append(dict(seed=seed,case=case,updated=model(pairs)))
    except StudyBudget:
        print("Training reservation ceiling reached",flush=True)
    data=dict(prior=prior,policy=model(pairs),pairs=pairs,updates=history,training_reservations=reservations(),
              design=sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest())
    save(path,data)
    print("FROZEN",data["policy"],flush=True)
    return data


def refit():
    paths=load_training(range(40,44))+additional_training()
    before=len(paths)
    for file in sorted(ROOT.glob("*-52-continue.json")):
        row=read(file)
        if row["carries"]:
            paths.append(training_path(row,0,True))
    for file in sorted(ROOT.glob("*-probe.json")):
        row=read(file)
        (i,)=[j for j,d in enumerate(row["decisions"]) if d["choice"]=="replan"]
        inds=[c["index"] for c in row["carries"]]
        if i in inds:
            paths.append(training_path(row,inds.index(i),False))
    frozen=fit(paths,.1)
    save(ROOT/"refit.json",dict(paths=len(paths),new_paths=len(paths)-before,transitions=sum(len(p[1])-p[3] for p in paths),model=frozen))
    return frozen


def exact_scores(frozen):
    from .offline_q_sweep import SPLITS
    result={}
    for name,(directory,seeds) in SPLITS.items():
        bank=archive(directory,seeds)
        result[name]={m:evaluate(bank,frozen,m,0.,None) for m in ("fitted_q","qmdp")}
    save(ROOT/"archived-evaluation.json",result)


def main():
    with (ROOT/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert len(list((EXPANDED/"generations").glob("*.json")))==252
        data=training()
        assert data["design"]==sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()
        if not (ROOT/"archived-evaluation.json").exists():
            exact_scores(refit())
        try:
            for seed in range(236,240):
                for case in cases(seed):
                    run(case,seed,"native",TOTAL_LIMIT)
                    run(case,seed,"continue",TOTAL_LIMIT)
                    run(case,seed,"learner",TOTAL_LIMIT,ROOT,"continue",data["policy"])
                    learner=read(ROOT/f"{case}-{seed}-learner.json")
                    rule=CameraRule()
                    same=all(rule(d["observation"])==d["choice"] for d in learner["decisions"])
                    run(case,seed,"rule",TOTAL_LIMIT,ROOT,"learner" if same else "continue")
        except StudyBudget:
            print("Overall reservation ceiling reached",flush=True)
        print("FINISHED",reservations(),flush=True)


if __name__=="__main__":
    main()
