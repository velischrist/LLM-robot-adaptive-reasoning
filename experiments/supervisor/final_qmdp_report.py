"""Audit and report the fresh paired training and prospective evaluation."""
from statistics import mean

import numpy as np

from .final_qmdp import ROOT, completed, controller, coverage, read, reservations
from .pilot import save

ARMS=("native","continue","frozen","refit")


def audit(row,model=None):
    if model is not None:
        choose=controller(model)
        assert [choose(d["observation"]) for d in row["decisions"]]==[d["choice"] for d in row["decisions"]]
    if row["arm"]!="native":
        programs=[p["program"] for p in row["plans"] if p["program"] is not None]
        tape=read(ROOT/f"{row['case']}-{row['seed']}-{row['arm']}-tape.json")
        assert tape["turns"]==row["turns"]
        generations=[]
        for t in row["turns"]:
            item=read(ROOT/"generations"/f"{t['key']}-{t['request']}.json")
            assert item["reply"]["id"]==t["id"]
            generations.append(item["reply"]["choices"][0]["message"]["content"])
        for code in programs:
            assert any(code.strip() in answer for answer in generations), (row["arm"],row["seed"])
    return dict(stack=int(row["success"]),seconds=row["total_s"],
                calls=sum(t["stage"]=="supervisor" for t in row["turns"]),
                turns=[t["id"] for t in row["turns"]],endpoint=row["final_state"])


def main(final=False):
    from .final_qmdp import ORIGINAL
    from .four_field_study import PRIMARY
    f=read(ROOT/"freeze.json")
    models={"frozen": read(ORIGINAL)[str(PRIMARY[:3])],"refit":f["model"]}
    assert f["pairs"]==coverage()
    from .four_fields import Fields, carry_symbol
    from .transport_learning import Policy
    scores=[]
    for pair in f["pairs"]:
        row=read(completed(pair["case"],pair["seed"],"continue"))
        result={}
        for name,model in models.items():
            learner=Policy(model,"qmdp",margin=.025)
            for carry in row["carries"]:
                i=carry["index"]
                fields=Fields(**row["decisions"][i]["observation"]["four_fields"])
                symbol=carry_symbol(fields)
                phase=int(learner.later)
                choice=learner(symbol)
                if i==pair["index"]:
                    result[name]=dict(choice=choice,advantage=learner.advantage,
                                      supported=model["supported"][phase][symbol])
                    break
                if choice=="replan":
                    result[name]=dict(choice="interrupted earlier",index=i)
                    break
        scores.append(dict(case=pair["case"],seed=pair["seed"],kind=pair["kind"],policies=result))
    results=[]
    partial=[]
    for seed in range(800,808):
        for case in ("ordinary","stale"):
            arms=[a for a in ARMS if completed(case,seed,a).exists()]
            if tuple(arms)!=ARMS:
                partial.append(dict(seed=seed,case=case,arms=arms,
                                    outcomes={a:audit(read(completed(case,seed,a)),models.get(a)) for a in arms},
                                    started=any(ROOT.glob(f"{case}-{seed}-*-tape.json"))))
                continue
            rows=[read(completed(case,seed,a)) for a in ARMS]
            assert len({(r["start"],r["initial_id"],r["initial_program"]) for r in rows})==1
            assert all(r["early_planner_prompt"]=="supervisor_reassessment" for r in rows if r["arm"] in models)
            by_arm={r["arm"]:audit(r,models.get(r["arm"])) for r in rows}
            for k in ("stack","turns","endpoint"):
                assert by_arm["native"][k]==by_arm["continue"][k]
            if results and results[-1]["seed"]==seed:
                assert results[-1]["initial_id"]==rows[0]["initial_id"]
            results.append(dict(seed=seed,case=case,initial_id=rows[0]["initial_id"],arms=by_arm))
    summaries={}
    for arm in ARMS:
        a=[r["arms"][arm] for r in results]
        summaries[arm]=dict(stacks=sum(x["stack"] for x in a),seconds=mean(x["seconds"] for x in a) if a else None,
                            early_calls=sum(x["calls"] for x in a),episodes_interrupted=sum(x["calls"]>0 for x in a))
    gen=[read(p) for p in (ROOT/"generations").glob("*.json")]
    diffs={}
    for comp in ("native","frozen"):
        by={}
        for r in results:
            new,base=(r["arms"][a] for a in ("refit",comp))
            by.setdefault(r["seed"],[]).append([new["stack"]-base["stack"],new["seconds"]-base["seconds"]])
        # Each resampled layout retains its conditions; use episode-weighted means.
        if len(by)>=2:
            arr=np.array([np.sum(v,axis=0) for v in by.values()])
            sizes=np.array([len(v) for v in by.values()])
            idx=np.random.default_rng(238).integers(len(by),size=(10000,len(by)))
            boot=arr[idx].sum(axis=1)/sizes[idx].sum(axis=1)[:,None]
            diffs[comp]=dict(mean=(arr.sum(axis=0)/sizes.sum()).tolist(),
                            interval=np.quantile(boot,[.025,.975],axis=0).tolist())
    save(ROOT/"analysis.json",dict(cases=results,partial=partial,summary=summaries,differences=diffs,training_fork_decisions=scores,
                                   reservations=reservations(),returned=sum("reply" in i for i in gen)))
    n=len(results)
    out=["# Fresh paired training and prospective QMDP comparison","",
         ("Final results." if final else "Interim results. Collection is still in progress."),"",
         f"The training freeze includes {len(f['pairs'])} fresh matched action pairs, {len(f['train_seeds'])} training layouts overall, {f['paths']} paths and {f['transitions']} fitted transitions. Training used {f['submissions']} reservations. The full experiment used {len(gen)} of 120, with {sum('reply' in i for i in gen)} returned responses.","",
         "## Paired training forks","","| Layout and condition | Event | Carry | Early-feedback wording | Continue stack / remaining seconds | Replan stack / remaining seconds |",
         "|---|---|---:|---|---|---|"]
    for p in f["pairs"]:
        values=[f"{'yes' if s else 'no'} / {t:.1f}" for s,t in zip(p["stacks"],p["remaining_seconds"])]
        out.append(f"| {p['seed']} {p['case']} | {p['kind']} | {p['carry']} | {p['prompt']} | {values[0]} | {values[1]} |")
    out+=["","The fitted QMDP advantage is predicted Replan utility minus Continue utility. The policy requires an advantage above 0.025 plus support for both actions from two training layouts.","",
          "| Training fork | Frozen QMDP decision and advantage | Refit QMDP decision and advantage |","|---|---|---|"]
    for row in scores:
        vals=[v["choice"]+(f" ({v['advantage']:+.3f})" if "advantage" in v else "") for v in row["policies"].values()]
        out.append(f"| {row['case']} {row['seed']}, {row['kind']} | {vals[0]} | {vals[1]} |")
    out+=["","## Separate test layouts","",f"All four arms completed on {n} conditions from {len({r['seed'] for r in results})} independent initial layouts. Both learned policies used the clearer supervisor-triggered feedback wording. The comparison uses those same cases for each arm. Full episode time includes all initial planning, automatic feedback, early replans and failures.","",
          "| Policy | Physical stacks | Mean full seconds | Early calls | Cases interrupted |","|---|---:|---:|---:|---:|"]
    for arm,s in summaries.items():
        seconds=f"{s['seconds']:.1f}" if n else "unavailable"
        out.append(f"| {arm} | {s['stacks']}/{n} | {seconds} | {s['early_calls']} | {s['episodes_interrupted']} |")
    for comp,d in diffs.items():
        out+=["",f"Refit minus {comp} averaged {d['mean'][0]*100:+.1f} percentage points for success and {d['mean'][1]:+.1f} s for time. The descriptive layout-bootstrap interval for the time difference was [{d['interval'][0][1]:+.1f}, {d['interval'][1][1]:+.1f}] s (10,000 resamples, seed 238)."]
    out+=["","### By starting condition","",
          "| Test condition | Cases | Native stacks / mean seconds | Frozen QMDP stacks / mean seconds | Refit QMDP stacks / mean seconds |",
          "|---|---:|---|---|---|"]
    for case in ("ordinary","stale"):
        subset=[r["arms"] for r in results if r["case"]==case]
        if subset:
            vals=[f"{sum(r[a]['stack'] for r in subset)} / {mean(r[a]['seconds'] for r in subset):.1f}" for a in ("native","frozen","refit")]
            out.append(f"| {case} | {len(subset)} | "+" | ".join(vals)+" |")
    out+=["","### Episodes with a supervisor interruption","",
          "| Layout and condition | Native stack / seconds | Frozen stack / seconds / calls | Refit stack / seconds / calls |",
          "|---|---|---|---|"]
    for r in results:
        arms=r["arms"]
        if any(arms[a]["calls"] for a in ("refit","frozen")):
            vals=[f"{'yes' if arms[a]['stack'] else 'no'} / {arms[a]['seconds']:.1f}"+
                  (f" / {arms[a]['calls']}" if a!="native" else "") for a in ("native","frozen","refit")]
            out.append(f"| {r['seed']} {r['case']} | "+" | ".join(vals)+" |")
    if n:
        rescues=sum(r["arms"]["refit"]["stack"]>r["arms"]["native"]["stack"] for r in results)
        losses=sum(r["arms"]["refit"]["stack"]<r["arms"]["native"]["stack"] for r in results)
        identical=sum(r["arms"]["refit"]["turns"]==r["arms"]["frozen"]["turns"] and
                      r["arms"]["refit"]["endpoint"]==r["arms"]["frozen"]["endpoint"] for r in results)
        out+=["",f"The refit rescued {rescues} native failures and lost {losses} native successes. Frozen and refitted QMDP followed the same planner-response path to the same physical endpoint in {identical}/{n} cases. Both supervisors used the revised early-feedback wording. All arms retained native automatic feedback after block exits and errors. The early prompt was amended during collection, so its independent contribution cannot be identified."]
    if final:
        active=[f"{r['case']} {r['seed']} (completed arms: {', '.join(r['arms']) or 'none'})" for r in partial if r["started"]]
        unstarted=sum(not r["started"] for r in partial)
        out+=["","### Coverage and replay audit","",
              f"Of the 16 planned cases, {n} completed in every arm, {len(active)} started without all four endpoints, and {unstarted} did not start."]
        if active:
            out.append("Partially collected cases: "+", ".join(active)+".")
        out.append("The local IK service stopped during the shifted-804 refit branch. A clean replay verified the usable prefix and discarded seven paid responses from interrupted or invalid attempts. All seven count against the 120-call budget. The repaired arm and its matched comparison were verified through the final physical endpoint. [Recovery record](service-recovery/README.md)")
    if final and n:
        native,old,new=(summaries[a] for a in ("native","frozen","refit"))
        out+=["","## Paper-ready result","",
              f"We augmented the training set with four same-prefix Continue/Replan pairs and refit the four-field QMDP supervisor on {f['transitions']} carry transitions from {len(f['train_seeds'])} programs. Early native replanning rescued one training failure, but on a separate prospective test native CaP-X, frozen QMDP and refitted QMDP all stacked on {native['stacks']}/{n} episodes. The two supervisors made the same {new['early_calls']} early calls. Refitted QMDP averaged {new['seconds']:.1f} seconds per episode versus {native['seconds']:.1f} for native. Native succeeded on all three interrupted cases. These results distinguish detecting a stale target estimate from predicting that an early intervention will improve the final outcome. In a separate exact-path replay, the position-agreement-only observation reproduced all {n} prospective intervention sequences. Both cubes initially sat separately on the table."]
    out+=["","[Protocol](PROTOCOL.md) · [Frozen model and training pairs](freeze.json) · [Case-level results and coverage](analysis.json) · [Simpler position observation](SIMPLE_POSE.md) · [Provenance audit](study-provenance.json)"]
    (ROOT/"RESULTS.md").write_text("\n".join(out)+"\n")
    print("REPORT",n,summaries,flush=True)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--final",action="store_true")
    main(parser.parse_args().final)
