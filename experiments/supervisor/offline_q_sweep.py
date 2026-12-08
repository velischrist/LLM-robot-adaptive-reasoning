"""Refit transport values and replay conservative policies on archived real CaP-X episodes."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .camera_rule import CameraRule
from .transport_learning import Policy, ROOT, T_REF, fit, load_training, training_path


OUTPUT = Path(__file__).with_name("offline_q_results")
EXPANDED = ROOT.with_name("expanded_results")
SPLITS = {"validation": (ROOT, range(100, 103)), "original_test": (ROOT, range(200, 206)),
          "expanded_test": (EXPANDED, range(220, 236))}
# Fixed independently of endpoints. Duplicate actions/turns use the first monitored arm.
ARMS = ("continue", "fitted_q", "qmdp", "fib", "revised", "rule")
MARGINS = (0., .025, .05, .1, .2)


@dataclass
class Trace:
    arm: str
    carries: list
    calls: tuple
    seconds: float
    success: bool
    turns: tuple
    first_stale: int | None


def read(path):
    return json.loads(path.read_text())


def archive(directory, seeds, arms=ARMS, *, completed_only=False):
    cases = {}
    for seed in seeds:
        for case in ("ordinary", "stale"):
            name = f"{case}-{seed}"
            if completed_only and not (directory / f"{name}-continue.json").is_file():
                continue
            native = read(directory / f"{name}-native.json")
            traces = []
            for arm in arms:
                file = directory / f"{name}-{arm}.json"
                if not file.exists():
                    continue
                row = read(file)
                assert (row["start"], row["initial_id"]) == (native["start"], native["initial_id"])
                calls = tuple(i for i,d in enumerate(row["decisions"]) if d["choice"] == "replan")
                assert len(calls) == sum(t["stage"]=="supervisor" for t in row["turns"])
                carries = [(c["index"], c["symbol"]) for c in row["carries"]]
                if arm == "continue":
                    assert row["final_state"] == native["final_state"] and row["turns"] == native["turns"]
                detector = CameraRule()
                stale = next((i for i,d in enumerate(row["decisions"]) if detector(d["observation"])=="replan"),None)
                traces.append(Trace(arm, carries, calls, row["total_s"], row["success"],
                                    tuple(t["id"] for t in row["turns"]), stale))
            cases[name] = (native["success"], native["total_s"], traces)
    return cases


def decisions(trace, model, method, margin, cap, stale_override=False):
    policy = Policy(model, method, margin=margin, max_replans=cap)
    calls = tuple(i for i,symbol in trace.carries if policy(symbol) == "replan")
    if stale_override and trace.first_stale is not None:
        assert cap == 1
        return (min((trace.first_stale, *calls)),)
    return calls


def evaluate(cases, model, method, margin, cap, stale_override=False):
    observed, missing = [], []
    native_triggers = 0
    for case,(native_success,native_s,traces) in cases.items():
        assert traces[0].arm == "continue"
        target = [decisions(t, model, method, margin, cap, stale_override) for t in traces]
        native_triggers += bool(target[0])
        matches = [t for t, actions in zip(traces,target) if actions == t.calls]
        if not matches:
            missing.append(case)
            continue
        first = matches[0]
        observed.append(dict(case=case, arm=first.arm, calls=len(first.calls), indices=first.calls,
                             success=first.success, seconds=first.seconds, native_success=native_success,
                             native_s=native_s, distinct_draw_paths=len(set(t.turns for t in matches))))
    n = len(observed)
    success = sum(r["success"] for r in observed)
    return dict(n=n, total=len(cases), success=success, trigger_cases=native_triggers, calls=sum(r["calls"] for r in observed),
                seconds=mean(r["seconds"] for r in observed) if n else None,
                delta_s=mean(r["seconds"]-r["native_s"] for r in observed) if n else None,
                rescues=sum(r["success"] and not r["native_success"] for r in observed),
                losses=sum(not r["success"] and r["native_success"] for r in observed),
                multiple_draw_cases=sum(r["distinct_draw_paths"]>1 for r in observed),
                success_low=success, success_high=success+len(missing), missing=missing, rows=observed)


def additional_training():
    paths = []
    for seed in range(44,52):
        for case in ("ordinary","stale"):
            control = read(EXPANDED / f"{case}-{seed}-continue.json")
            if control["carries"]:
                paths.append(training_path(control, 0, True))
            file = EXPANDED / f"{case}-{seed}-probe.json"
            if not file.exists():
                continue
            probe = read(file)
            (decision,) = [i for i,d in enumerate(probe["decisions"]) if d["choice"]=="replan"]
            assert probe["event_witness"] == control["event_witness"]
            indices = [c["index"] for c in probe["carries"]]
            fork = indices.index(decision)
            assert probe["carries"][:fork+1] == control["carries"][:fork+1]
            paths.append(training_path(probe, fork, False))
    return paths


def main():
    OUTPUT.mkdir(exist_ok=True)
    frozen = read(ROOT / "policies.json")
    paths = load_training(range(40,44))
    models = {}
    for reward, lam in (("additive",.1),("additive",0.),("additive",.5),
                        ("discounted_success",.1),("discounted_success",.5)):
        model = fit(paths, lam, objective=reward)
        if reward == "additive":
            for key, value in frozen[str(lam)].items():
                np.testing.assert_allclose(model[key], value, atol=1e-10, rtol=1e-10)
            model = frozen[str(lam)]
        models[reward,lam] = model
    banks = {s: archive(directory,seeds) for s,(directory,seeds) in SPLITS.items()}
    for split, cases in banks.items():
        for _, _, traces in cases.values():
            for trace in traces:
                if trace.arm in ("fitted_q","qmdp","fib"):
                    assert decisions(trace,frozen["0.1"],trace.arm,0.,None) == trace.calls, (split,trace.arm)
    selected, records, witnesses = {}, [], {}
    for method in ("fitted_q","qmdp"):
        candidates = []
        for (reward, lam), model in models.items():
            for margin in MARGINS:
                for cap in (None,1):
                    config = dict(method=method,reward=reward,lam=lam,margin=margin,cap=cap)
                    val = evaluate(banks["validation"],model,method,margin,cap)
                    if val["n"] == val["total"]:
                        candidates.append(((-val["success"],val["calls"],val["seconds"]), config))
        best, choice = min(candidates, key=lambda x:x[0])
        selected[method] = dict(config=choice, validation_ties=sum(rank==best for rank,_ in candidates))
        for (reward, lam), model in models.items():
            for margin in MARGINS:
                for cap in (None,1):
                    config = dict(method=method,reward=reward,lam=lam,margin=margin,cap=cap)
                    for split, cases in banks.items():
                        result = evaluate(cases,model,method,margin,cap)
                        witness = result.pop("rows")
                        if config == choice:
                            witnesses.setdefault(method,{})[split] = witness
                        result["missing"]=" ".join(result["missing"])
                        records.append(dict(**config,split=split,selected=config==choice,**result))
    # Post-hoc resolution check and a camera override. These do not enter validation selection.
    for margin in (0., .001, .005, .007, .01, .025):
        for override in (False, True):
            for split, cases in banks.items():
                result = evaluate(cases, frozen["0.1"], "fitted_q", margin, 1, override)
                result.pop("rows")
                result["missing"]=" ".join(result["missing"])
                records.append(dict(method="camera_or_q" if override else "fitted_q_zoom",reward="additive",
                                    lam=.1,margin=margin,cap=1,split=split,selected=False,**result))
    for row in records:
        row["train_layouts"] = 4
    augmented = paths + additional_training()
    for reward in ("additive", "discounted_success"):
        model = fit(augmented, .1, objective=reward)
        for method in ("fitted_q","qmdp"):
            for margin in (0.,.025):
                for cap in (None,1):
                    for split,cases in banks.items():
                        result = evaluate(cases,model,method,margin,cap)
                        result.pop("rows")
                        result["missing"]=" ".join(result["missing"])
                        records.append(dict(method=method,reward=reward,lam=.1,margin=margin,cap=cap,
                                            split=split,selected=False,train_layouts=12,**result))
    with (OUTPUT/"sweep.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (OUTPUT/"selection.json").write_text(json.dumps(dict(selected=selected, matched=witnesses, training={
        str(n): dict(paths=len(ps),transitions=sum(len(seq)-skip for _,seq,_,skip,_ in ps))
        for n,ps in [(4,paths),(12,augmented)]}),indent=2)+"\n")
    with (OUTPUT/"original-call-audit.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(("case","carry_number","decision_number","symbol","predicted_advantage",
                         "episode_native_success","episode_q_success","episode_delta_seconds"))
        for case,(success,seconds,traces) in banks["expanded_test"].items():
            trace=next(t for t in traces if t.arm=="fitted_q")
            policy=Policy(frozen["0.1"],"fitted_q")
            for j,(index,symbol) in enumerate(trace.carries,1):
                if policy(symbol)=="replan":
                    writer.writerow((case,j,index+1,symbol,policy.advantage,success,trace.success,trace.seconds-seconds))
    print(f"{len(records)} split/configuration results saved in {OUTPUT}")
    print(selected)


if __name__ == "__main__":
    main()
