"""Fit three conservative transport policies offline, with identical data and split membership."""
import csv
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from statistics import mean

import numpy as np

from .four_fields import CARRY_LEVELS, SIMPLE_CARRY_LEVELS, archived_fields, carry_symbol
from .offline_q_sweep import ARMS, EXPANDED, SPLITS, archive, evaluate, read
from .transport_learning import METHODS, ROOT, T_REF, fit, fit_model, training_path

ROUND = ROOT.with_name("third_carry_results")
OUT = ROOT.with_name("four_field_results")
FACTORS = np.array(list(product(*(range(len(levels)) for levels in CARRY_LEVELS))))
REWARDS = (("additive",.1),("additive",0.),("additive",.5),("discounted_success",.1))
SOURCES = {**SPLITS, "third_test":(ROUND,range(236,240))}
PRIMARY = ("additive",.1,False,0.,None)


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def observations(path,row, *, pose_only=False):
    fields = archived_fields(row,read(path.with_name(path.stem+"-tape.json")),pose_only=pose_only)
    assert len(fields)==len(row["carries"])
    return fields


def training(*, pose_only=False):
    files=[]
    for seed in range(40,44):
        for case in ("ordinary","stale"):
            for arm,skip in (("continue",0),("first",0),("twice",1)):
                files.append((ROOT/f"{case}-{seed}-{arm}.json",skip))
    for directory,seeds in ((EXPANDED,range(44,52)),(ROUND,[52])):
        for seed in seeds:
            for case in ("ordinary","stale"):
                files.append((directory/f"{case}-{seed}-continue.json",0))
                if directory==EXPANDED:
                    files.append((directory/f"{case}-{seed}-probe.json",None))
    files += [(path,None) for path in sorted(ROUND.glob("*-probe.json"))]
    old,new,ledger=[],[],[]
    for path,skip in files:
        if not path.is_file():
            continue
        row=read(path)
        indices=[c["index"] for c in row["carries"]]
        if skip is None:
            (fork,)=[i for i,d in enumerate(row["decisions"]) if d["choice"]=="replan"]
            if fork not in indices:
                continue
            skip=indices.index(fork)
        if len(indices)<=skip:
            continue
        old_path=training_path(row,skip,row["arm"]=="continue")
        old.append(old_path)
        seed,seq,end,_,base=old_path
        obs=observations(path,row,pose_only=pose_only)
        levels=SIMPLE_CARRY_LEVELS if pose_only else CARRY_LEVELS
        new.append((seed,[(carry_symbol(f,levels),a,t) for f,(_,a,t) in zip(obs,seq,strict=True)],end,skip,base))
        for j in range(skip,len(seq)):
            ledger.append(dict(seed=seed,case=row["case"],arm=row["arm"],phase="later" if j else "first",
                               decision=indices[j]+1,symbol=seq[j][0],action=seq[j][1],**vars(obs[j])))
    return {"current":old,"four":new},ledger


def banks(split):
    directory,seeds=SOURCES[split]
    old=archive(directory,seeds,arms=(*ARMS,"learner","risk","calibrated_risk"))
    new={}
    for name,(success,seconds,traces) in old.items():
        updated=[]
        for t in traces:
            path=directory/f"{name}-{t.arm}.json"
            obs=observations(path,read(path))
            updated.append(replace(t,carries=[(i,carry_symbol(f)) for (i,_),f in zip(t.carries,obs,strict=True)]))
        new[name]=success,seconds,updated
    return {"current":old,"four":new}


def make_models(representation,paths):
    factors=FACTORS if representation=="four" else None
    dynamics=fit_model(paths,factors=factors)
    models={}
    for reward,lam in REWARDS:
        for pooled in ((False,True) if factors is not None else (False,)):
            models[reward,lam,pooled]=fit(paths,lam,objective=reward,factors=factors,
                                         pool_support=pooled,dynamics=dynamics)
    return models


def candidates(models):
    for reward,lam,pooled in models:
        for margin,cap in product((0.,.025),(None,1)):
            yield reward,lam,pooled,margin,cap
    yield "additive",.1,False,0.,0  # Fully identified validation fallback.


def selection(bank,models,method):
    trials=[]
    for config in candidates(models):
        r=evaluate(bank,models[config[:3]],method,*config[3:])
        if r["n"]==r["total"]:
            utility=r["success"]/r["n"]-.1*r["seconds"]/T_REF
            rank=(utility,-r["calls"])
        else:
            rank=None
        trials.append(dict(config=config,coverage=r["n"],success_matched=r["success"],calls_matched=r["calls"],
                           seconds_matched=r["seconds"],rank=rank))
    best=max(t["rank"] for t in trials if t["rank"] is not None)
    return next(t["config"] for t in trials if t["rank"]==best),trials


def compare(left,right):
    a={r["case"]:r for r in left["rows"]}
    b={r["case"]:r for r in right["rows"]}
    common=sorted(a.keys() & b.keys())
    return dict(n=len(common),cases=common,
                stacks=[sum(int(rows[k]["success"]) for k in common) for rows in (a,b)],
                seconds=[mean(rows[k]["seconds"] for k in common) if common else None for rows in (a,b)],
                calls=[sum(rows[k]["calls"] for k in common) for rows in (a,b)])


def main():
    OUT.mkdir(exist_ok=True)
    paths,ledger=training()
    assert len(paths["current"])==55 and len(ledger)==147
    with (OUT/"training-fields.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=ledger[0]);w.writeheader();w.writerows(ledger)
    groups=defaultdict(lambda:[set(),set()])
    for r in ledger:
        groups[r["phase"],r["target_agreement"]][r["action"]].add(r["seed"])
    support={f"{p}/{a}":[len(s) for s in by_action] for (p,a),by_action in sorted(groups.items())}
    validation=banks("validation")
    models={name:make_models(name,x) for name,x in paths.items()}
    for key,value in read(ROUND/"refit.json")["model"].items():
        np.testing.assert_allclose(models["current"][PRIMARY[:3]][key],value,atol=1e-10,rtol=1e-10)
    frozen={}
    for name,ms in models.items():
        for method in METHODS:
            config,trials=selection(validation[name],ms,method)
            frozen[f"{name}/{method}"]=dict(config=config,trials=trials)
    save("freeze.json",dict(selection=frozen,training_layouts=list(range(40,53)),train_paths=55,transitions=147,
                            support=support,levels=CARRY_LEVELS,protocol_sha256=sha256((OUT/"PROTOCOL.md").read_bytes()).hexdigest()))
    for name,ms in models.items():
        used={PRIMARY[:3]}|{tuple(frozen[f"{name}/{method}"]["config"][:3]) for method in METHODS}
        save(f"{name}-models.json",{str(k):ms[k] for k in sorted(used)})
    studies={}; pooled_banks={name:{} for name in paths}
    for split in SOURCES:
        datasets=validation if split=="validation" else banks(split)
        studies[split]=datasets
        if split!="validation":
            for name in paths:
                assert not pooled_banks[name].keys() & datasets[name].keys()
                pooled_banks[name].update(datasets[name])
    studies["all_test"]=pooled_banks
    results={};comparison={}
    for split,datasets in studies.items():
        results[split]={};comparison[split]={}
        for setting in ("primary","validation_selected","same_margin_diagnostic"):
            for method in METHODS:
                rr=[]
                for name,bank in datasets.items():
                    config={"primary":PRIMARY, "validation_selected":frozen[f"{name}/{method}"]["config"],
                            "same_margin_diagnostic":("additive",.1,False,.025,None)}[setting]
                    result=evaluate(bank,models[name][config[:3]],method,*config[3:])
                    result["call_lower_bound"]=result["calls"]+len(result["missing"])
                    result["total_calls"]=(result["calls"] if not result["missing"] else
                                           result["trigger_cases"] if config[-1] in (0,1) else None)
                    results[split][f"{setting}/{method}/{name}"]=result
                    rr.append(result)
                comparison[split][f"{setting}/{method}"]=compare(*rr)
    save("evaluation.json",dict(evaluations=results,common=comparison))
    records=[]
    for split,settings in results.items():
        for key,r in settings.items():
            setting,method,representation=key.split("/")
            records.append(dict(split=split,setting=setting,method=method,representation=representation,
                                cases=r["total"],matched=r["n"],matched_stacks=r["success"],
                                matched_mean_seconds=r["seconds"],matched_calls=r["calls"],
                                trigger_cases=r["trigger_cases"],total_calls=r["total_calls"],
                                minimum_calls=r["call_lower_bound"],minimum_stacks=r["success_low"],
                                maximum_stacks=r["success_high"]))
    with (OUT/"comparison.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    selected=results["all_test"]["validation_selected/qmdp/four"]
    controls=results["all_test"]["validation_selected/qmdp/current"]
    # Descriptive paired uncertainty on the previously used test archive.
    grouped=defaultdict(list)
    for row,control in zip(selected["rows"],controls["rows"],strict=True):
        assert row["case"]==control["case"] and not control["calls"]
        grouped[row["case"].split("-")[-1]].append(
            [int(row["success"])-int(row["native_success"]),row["seconds"]-row["native_s"],
             row["seconds"]-control["seconds"]])
    assert len(grouped)==26 and all(len(pair)==2 for pair in grouped.values())
    diff=np.array([np.mean(pair,axis=0) for pair in grouped.values()])
    rng=np.random.default_rng(238)
    resamples=diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(axis=1)
    save("paired-estimates.json",dict(columns=["stack_rate_vs_native","seconds_vs_native","seconds_vs_monitored"],
                                      mean=diff.mean(axis=0).tolist(),
                                      percentile_95=np.quantile(resamples,[.025,.975],axis=0).tolist(),
                                      seed=238,layout_resamples=10000))
    print("Frozen choices",{k:v["config"] for k,v in frozen.items()})
    for k,r in results["all_test"].items():
        print(k,r["trigger_cases"],r["n"],r["success_low"],r["success_high"],r["total_calls"],round(r["seconds"],1))


if __name__=="__main__":
    main()
