"""One-field ablation of QMDP. All thresholds and the other fields stay fixed."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import dist
from statistics import median

import numpy as np

from .final_qmdp import ROOT, MARGIN, read
from .four_fields import Fields, SIMPLE_CARRY_LEVELS, carry_symbol
from .four_field_study import ARMS, SOURCES, EXPANDED, ROUND, ROOT as HISTORICAL, observations, training
from .offline_q_sweep import archive, evaluate
from .pilot import save
from .transport_learning import fit, fit_model, training_path

MODEL=ROOT/"simple-pose-model.json"
FACTORS=np.array(list(product(*(range(len(l)) for l in SIMPLE_CARRY_LEVELS))))


def symbols(path,row):
    fields=observations(path,row,pose_only=True)
    symbols=[]
    for c,f in zip(row["carries"],fields,strict=True):
        live=row["decisions"][c["index"]]["observation"].get("four_fields")
        if live is not None:
            f=replace(Fields(**live),target_agreement=f.target_agreement)
        symbols.append(carry_symbol(f,SIMPLE_CARRY_LEVELS))
    return symbols


def freeze():
    if MODEL.exists():
        return read(MODEL)["model"]
    original=read(ROOT/"freeze.json")
    paths=training(pose_only=True)[0]["four"]
    for filename in original["new_files"]:
        path=ROOT/filename
        row=read(path)
        base=row["arm"]=="continue"
        calls=[i for i,d in enumerate(row["decisions"]) if d["choice"]=="replan"]
        skip=0 if base else [c["index"] for c in row["carries"]].index(calls[0])
        seed,seq,end,_,_=training_path(row,skip,base)
        paths.append((seed,[(s,a,t) for s,(_,a,t) in zip(symbols(path,row),seq,strict=True)],end,skip,base))
    assert len(paths)==original["paths"] and sum(len(seq)-skip for _,seq,_,skip,_ in paths)==original["transitions"]
    model=fit(paths,.1,factors=FACTORS,dynamics=fit_model(paths,factors=FACTORS,mode_levels=(1,2)))
    save(MODEL,dict(levels=SIMPLE_CARRY_LEVELS,paths=len(paths),transitions=original["transitions"],margin=MARGIN,
                    train_seeds=original["train_seeds"],model=model))
    return model


def replay(directory,seeds,arms,model,*,only_complete=False):
    bank=archive(directory,seeds,arms=arms,completed_only=only_complete)
    if only_complete:
        bank={k:v for k,v in bank.items() if {t.arm for t in v[2]}==set(arms)}
    rich=read(ROOT/"freeze.json")["model"]
    both=[]
    for simple,m in ((False,rich),(True,model)):
        updated={}
        for name,(success,seconds,traces) in bank.items():
            converted=[]
            for trace in traces:
                path=directory/f"{name}-{trace.arm}.json"
                row=read(path)
                if simple:
                    vals=symbols(path,row)
                elif directory==ROOT:
                    vals=[carry_symbol(Fields(**row["decisions"][c["index"]]["observation"]["four_fields"])) for c in row["carries"]]
                else:
                    vals=[carry_symbol(f) for f in observations(path,row)]
                converted.append(replace(trace,carries=[(i,s) for (i,_),s in zip(trace.carries,vals,strict=True)]))
            updated[name]=success,seconds,converted
        both.append(evaluate(updated,m,"qmdp",MARGIN,None))
    return both


def sensor_audit():
    comparisons=[]
    for directory,seeds in ((HISTORICAL,range(40,44)),(EXPANDED,range(44,52)),(ROUND,[52]),(ROOT,range(700,716))):
        for seed in seeds:
            for path in sorted(directory.glob(f"*-{seed}-continue.json")):
                row=read(path)
                events=read(path.with_name(path.stem+"-tape.json"))["perception"]
                for c in row["carries"]:
                    current=row["decisions"][c["index"]]["observation"]["cubes"]["green"]
                    prefix=events[:c["counts"]["perception"]]
                    event=next((e for e in reversed(prefix) if e["name"]=="get_object_pose" and
                               "green" in e["arguments"].get("object_name","") and e["error"] is None),None)
                    if current["visible"] and event and event["step"]==c["step"] and event["after"]==c["state"]:
                        comparisons.append(dict(seed=seed,case=row["case"],index=c["index"],
                                                xy_metres=dist(current["xyz"][:2],event["result"][0][:2])))
    times=[e["seconds"] for p in ROOT.glob("*-7??-native-tape.json") for e in read(p)["perception"]
           if e["name"]=="get_object_pose" and "green" in e["arguments"].get("object_name","") and e["error"] is None]
    return dict(observed_native_green_calls=len(times),median_native_seconds=median(times),
                same_state_pairs=comparisons,median_disagreement_m=median(x["xy_metres"] for x in comparisons),
                threshold_crossings=sum(x["xy_metres"]>=.035 for x in comparisons))


def report():
    earlier=read(ROOT/"simple-pose-archive.json")["evaluations"]
    final=read(ROOT/"simple-pose-fresh.json")["evaluations"]
    audit=sensor_audit()
    save(ROOT/"pose-sensor-audit.json",audit)
    lines=["# Does QMDP need the placement projection?","",
           "The secondary offline policy replaces only the fourth field with matches, changed or unknown. It compares the last successful program read of the target cube with the current RGB-D estimate in the robot base frame. A horizontal gap of at least 3.5 cm counts as changed. Neither the pending motion's destination nor the projected position of red enters this field. At the eligible carries the target is green. The three other fields, support gate, reward and 0.025 margin are identical. Both models used the same 70 paths from 23 training programs and 196 transitions.","",
           "| Cohort | QMDP representation | Cases matched / total | Stacks on matches | Mean matched seconds | Cases interrupted | Early calls on matches |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for split,pair in {**earlier,**final}.items():
        for label,r in zip(("with projection","pose agreement only"),pair):
            seconds=f"{r['seconds']:.1f}" if r["n"] else "unavailable"
            lines.append(f"| {split} | {label} | {r['n']}/{r['total']} | {r['success']} | {seconds} | {r['trigger_cases']} | {r['calls']} |")
    for group,tests in (("previously examined tests",[p for k,p in earlier.items() if k!="validation"]),
                        ("the fresh common test cases",list(final.values()))):
        total=sum(pair[0]["total"] for pair in tests)
        same=0
        for rich,simple in tests:
            rich_paths={r["case"]:r["indices"] for r in rich["rows"]}
            same+=sum(r["case"] in rich_paths and r["indices"]==rich_paths[r["case"]] for r in simple["rows"])
        lines+=["",f"The recorded intervention sequence is identical for the two encoders in {same} of {total} cases on {group}. Times in this table are exact-path replay estimates on the first matching monitored arm. The prospective table reports the separately timed live arms, including their online overhead."]
    lines+=["",f"The native green pose API took a median {audit['median_native_seconds']:.2f} seconds over {audit['observed_native_green_calls']} successful calls in fresh native training trajectories. We found {len(audit['same_state_pairs'])} training carries with visible green and a native pose query at the identical simulator step and physical digest. {audit['threshold_crossings']} comparisons crossed the 3.5 cm threshold on that unchanged state. This measures estimator disagreement at those observed checkpoints. A same-API supervisor would require a separate native pose measurement at each decision and its latency would enter episode time.","",
            "[Frozen simple model](simple-pose-model.json) · [Pose measurement audit](pose-sensor-audit.json) · [Fresh replay](simple-pose-fresh.json) · [Prospective live comparison](RESULTS.md)"]
    (ROOT/"SIMPLE_POSE.md").write_text("\n".join(lines)+"\n")


def main(final):
    m=freeze()
    if final:
        groups={"fresh_common_cases":replay(ROOT,range(800,808),("continue","frozen","refit"),m,only_complete=True)}
    else:
        groups={s:replay(p,seeds,(*ARMS,"learner","risk","calibrated_risk"),m) for s,(p,seeds) in SOURCES.items()}
    for name,pair in groups.items():
        print(name,[(r["total"],r["n"],r["success"],r["trigger_cases"],r["calls"],round(r["seconds"],1) if r["n"] else None) for r in pair])
    save(ROOT/("simple-pose-fresh.json" if final else "simple-pose-archive.json"),
         dict(order=["rich","simple"],evaluations=groups))
    if final:
        report()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--final",action="store_true")
    main(parser.parse_args().final)
