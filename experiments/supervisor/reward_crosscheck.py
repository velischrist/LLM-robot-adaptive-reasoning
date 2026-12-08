"""Reward sensitivity of frozen four-field QMDP using training and validation only."""
from dataclasses import replace
from math import log
from statistics import mean

import numpy as np

from .four_fields import Fields, carry_symbol
from .four_field_study import EXPANDED, FACTORS, OUT, ROOT, ROUND, banks, observations, save, training
from .offline_q_sweep import Trace, archive, evaluate, read
from .transport_learning import Policy, fit, fit_model


# Same margin, phase, support rule and solver for every reward. One new interpretable
# discount gives a successful rollout half weight after two reference durations.
REWARDS = {"original": ("additive", .1), "success_only": ("additive", 0.),
           "higher_time_cost": ("additive", .5), "zero_failure": ("discounted_success", .1),
           "zero_failure_faster": ("discounted_success", log(2)/2)}
MARGIN = .025
TRIGGER = carry_symbol(Fields("move","close_ok","unknown","aims_at_old"))


def rich_trace(path, row):
    fields = observations(path, row)
    calls = tuple(i for i,d in enumerate(row["decisions"]) if d["choice"]=="replan")
    assert len(calls)==sum(t["stage"]=="supervisor" for t in row["turns"])
    return Trace(path.stem, [(c["index"],carry_symbol(f)) for c,f in zip(row["carries"],fields,strict=True)],
                 calls, row["total_s"], row["success"], tuple(t["id"] for t in row["turns"]), None)


def train_bank(seed):
    directory = ROOT if seed<44 else EXPANDED if seed<52 else ROUND
    cases = archive(directory,[seed],arms=("continue",))
    for case,(success,seconds,traces) in cases.items():
        native = read(directory/f"{case}-native.json")
        paths = [directory/f"{case}-{arm}.json" for arm in ("continue","first","twice","probe")]
        if directory != ROUND:
            paths.append(ROUND/f"{case}-probe.json")
        converted = []
        for path in paths:
            if path.exists():
                row=read(path)
                assert (row["start"],row["initial_id"])==(native["start"],native["initial_id"])
                trace=rich_trace(path,row)
                converted.append(replace(trace,arm="continue") if not converted else trace)
        assert not converted[0].calls and converted[0].turns==traces[0].turns
        cases[case] = success,seconds,converted
    return cases


def summary(results):
    rows = [row for result in results for row in result["rows"]]
    unknown = [case for result in results for case in result["missing"]]
    return dict(matched=len(rows), successes=sum(r["success"] for r in rows),
                seconds=mean(r["seconds"] for r in rows), calls_matched=sum(r["calls"] for r in rows),
                trigger_cases=sum(r["trigger_cases"] for r in results),
                rescues=sum(r["rescues"] for r in results), losses=sum(r["losses"] for r in results),
                missing=unknown, rows=rows)


def main():
    representations,ledger=training()
    paths=representations["four"]
    seeds=sorted({p[0] for p in paths})
    assert seeds==list(range(40,53))
    validation=banks("validation")["four"]
    results={name:[] for name in REWARDS}
    decisions={name:{} for name in REWARDS}
    val={}
    controls=[]
    for held in [*seeds,None]:
        bank=validation if held is None else train_bank(held)
        train=[p for p in paths if p[0]!=held]
        dynamics=fit_model(train,factors=FACTORS)
        for name,(reward,penalty) in REWARDS.items():
            model=fit(train,penalty,objective=reward,factors=FACTORS,dynamics=dynamics)
            action=Policy(model,"qmdp",margin=MARGIN)
            choice=action(TRIGGER)
            decisions[name][str(held)]=dict(choice=choice,advantage=action.advantage,
                                           supported=bool(model["supported"][0][TRIGGER]))
            r=evaluate(bank,model,"qmdp",MARGIN,None)
            if held is None:
                val[name]=summary([r])
                if name=="original":
                    frozen=read(OUT/"four-models.json")[str(("additive",.1,False))]
                    np.testing.assert_allclose(frozen["qmdp"],model["qmdp"],rtol=1e-10,atol=1e-10)
            else:
                results[name].append(r)
                if name=="original":
                    controls.append(evaluate(bank,model,"qmdp",MARGIN,0))

    oracle={}
    for case,(_,_,traces) in validation.items():
        # Consider only interventions at eligible carries. Deduplicate action paths in
        # replay precedence order, so hindsight cannot shop repeated draws or timings.
        unique={}
        for t in traces:
            if set(t.calls)<=set(i for i,_ in t.carries):
                unique.setdefault(t.calls,t)
        best=max(unique.values(),key=lambda t:(t.success,-t.seconds))
        oracle[case]=dict(continue_success=traces[0].success, best_success=best.success,
                          best_seconds=best.seconds, calls=best.calls, arm=best.arm)
    rescue_forks={}
    for case,best in oracle.items():
        if best["continue_success"] or not best["best_success"] or not best["calls"]:
            continue
        path=ROOT/f"{case}-{best['arm']}.json"
        episode=read(path)
        # Compare the first logged intervention with the frozen policy on the same prefix.
        policy=Policy(frozen,"qmdp",margin=MARGIN)
        for j,(carry,fields) in enumerate(zip(episode["carries"],observations(path,episode),strict=True)):
            symbol=carry_symbol(fields)
            decision=policy(symbol)
            if carry["index"]==best["calls"][0]:
                phase="later" if j else "first"
                matching=[r for r in ledger if r["phase"]==phase
                          and all(r[k]==v for k,v in vars(fields).items())]
                rescue_forks[case]=dict(carry_number=j+1,decision=decision,fields=vars(fields),
                                         advantage=policy.advantage,supported=frozen["supported"][int(j>0)][symbol],
                                         layouts_by_action=[sorted({r["seed"] for r in matching if r["action"]==a})
                                                            for a in (0,1)])
                break
            assert decision=="continue", "The frozen policy diverged before the candidate rescue."
    data={name:summary(rr) for name,rr in results.items()}
    data["always_continue"]=summary(controls)
    save("reward-crosscheck.json",dict(rewards=REWARDS, margin=MARGIN, crossfit=data, validation=val,
                                       trigger_leave_one_out=decisions, validation_hindsight=oracle, rescue_forks=rescue_forks))
    for scope,group in (("layout-out",data),("validation",val)):
        for name,r in group.items():
            print(scope,name,r["successes"],r["matched"],round(r["seconds"],1),r["trigger_cases"],r["rescues"],r["losses"])
    print("trigger instability under original",decisions["original"])
    print("validation hindsight",oracle)


if __name__=="__main__":
    main()
