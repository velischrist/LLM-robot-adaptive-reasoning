"""Summarize the targeted training update, complete test pairs, and refit support."""
from statistics import mean

from .offline_q_sweep import SPLITS, additional_training, archive, evaluate
from .transport_learning import fit, load_training
from .third_carry import ROOT, KINDS, TOTAL_LIMIT, cases, read, reservations
from .pilot import save


def main():
    data=read(ROOT/"freeze.json")
    rfit=read(ROOT/"refit.json")
    prior_sweep=read(ROOT.parent/"offline_q_results"/"selection.json")
    assert prior_sweep["training"]["12"]["transitions"]==128
    episodes={}
    for seed in range(236,240):
        for case in cases(seed):
            key=f"{case}-{seed}"
            episodes[key]={}
            for arm in ("native","continue","learner","rule"):
                p=ROOT/f"{key}-{arm}.json"
                if p.exists():
                    episodes[key][arm]=read(p)
    complete=[(key,arms) for key,arms in episodes.items() if len(arms)==4]
    summary={}
    for arm in ("native","continue","learner","rule"):
        rows=[a[arm] for key,a in complete]
        if rows:
            summary[arm]=dict(n=len(rows),stacked=sum(r["success"] for r in rows),seconds=mean(r["total_s"] for r in rows),
                              early=sum(t["stage"]=="supervisor" for r in rows for t in r["turns"]))
    for _,a in complete:
        assert all(r["start"]==a["native"]["start"] and r["initial_id"]==a["native"]["initial_id"] for r in a.values())
    newpairs={(h["seed"],h["case"]) for h in data["updates"]}
    coverage={key:list(arms) for key,arms in episodes.items()}
    generations=list((ROOT/"generations").glob("*.json"))
    used=len(generations)
    assert used==reservations()<=TOTAL_LIMIT
    save(ROOT/"analysis.json",dict(summary=summary,coverage=coverage,reservations=used,
                                   received=sum("reply" in read(p) for p in generations)))
    lines=["# Follow-up on a stale target or an aligned third carry","",
           f"Training used {data['training_reservations']} new submissions. The full round used {used} of the remaining 48. "
           f"The paired learner used {len(data['pairs'])} intervention pairs, including {len(newpairs)} newly collected pairs. "
           f"The separate fitted-Q and QMDP refit used {rfit['paths']} paths and {rfit['transitions']} carry transitions "
           "(previously 48 paths and 128 transitions). All validation and test layouts stayed out of every fit.","",
           "| First event | Old training programs | Old ΔU | Updated training programs | Updated ΔU | Frozen action |",
           "|---|---:|---:|---:|---:|---|"]
    def fmt(x):
        return "—" if x is None else f"{x:+.3f}"
    for k in KINDS:
        a,b=data["prior"][k],data["policy"][k]
        lines.append(f"| {k} | {a['programs']} | {fmt(a['advantage'])} | {b['programs']} | {fmt(b['advantage'])} | {b['action']} |")
    lines+=["","## Newly collected training forks","","Times below count only the remaining episode from the same pre-motion state. Both arms include all subsequent native feedback.","",
            "| Layout and condition | Event | Continue stack / s | Replan stack / s | ΔU |","|---|---|---:|---:|---:|"]
    for row in data["pairs"]:
        if (row["seed"],row["case"]) not in newpairs:
            continue
        def end(i):
            return f"{'yes' if row['success'][i] else 'no'} / {row['remaining_s'][i]:.1f}"
        lines.append(f"| {row['seed']} {row['case']} | {row['kind']} | {end(0)} | {end(1)} | {row['advantage']:+.3f} |")
    lines+=["","## Untouched test layouts","","All means below use only cases completed by all four arms. Full episode time includes failures, initial planning, early calls and automatic feedback.","",
            "| Policy | Stacked / complete | Mean full seconds | Early calls |","|---|---:|---:|---:|"]
    for arm,r in summary.items():
        lines.append(f"| {arm} | {r['stacked']}/{r['n']} | {r['seconds']:.1f} | {r['early']} |")
    lines+=["","| Layout/condition | Native | Learned | Camera rule |","|---|---|---|---|"]
    for key,arms in episodes.items():
        cells=[f"{'stacked' if arms[a]['success'] else 'failed'}, {arms[a]['total_s']:.1f} s" if a in arms else "—" for a in ("native","learner","rule")]
        lines.append("| "+" | ".join([key,*cells])+" |")
    lines+=["","## Supplemental Q refits","","These are retrospective evaluations on the previously used archive. Trigger cases count the first policy disagreement with native. A full endpoint is known only when all actions match a recorded trajectory. Bounds are possible stack counts over the entire split, conditional on archived draws.","",
            "| Archive | Method | Trigger cases | Exact outcomes / total | Possible stacks |","|---|---|---:|---:|---:|"]
    scores=read(ROOT/"archived-evaluation.json")
    for group in SPLITS:
        for m,r in scores[group].items():
            lines.append(f"| {group} | {m} | {r['trigger_cases']} | {r['n']}/{r['total']} | {r['success_low']}–{r['success_high']} |")
    bank=archive(ROOT,range(236,240),arms=("continue","learner","rule"),completed_only=True)
    old=fit(load_training(range(40,44))+additional_training(),.1)
    comparison={}
    lines+=["","## Do the conventional Q refits improve on the new cases?","",
            "The 12-program and 13-program fits use the same reward, margin and backup settings. This exact replay uses only new cases with a monitored Continue log and compares all methods on the same initial native draws.","",
            "| Training programs | Method | Trigger cases / available | Exact endpoints | Possible stacks |","|---:|---|---:|---:|---:|"]
    for size,m in ((12,old),(13,rfit["model"])):
        for method in ("fitted_q","qmdp"):
            r=evaluate(bank,m,method,0.,None)
            comparison[f"{size}-{method}"]=r
            lines.append(f"| {size} | {method} | {r['trigger_cases']}/{r['total']} | {r['n']} | {r['success_low']}–{r['success_high']} |")
    save(ROOT/"fresh-q-comparison.json",comparison)
    fixed=[]
    for directory,seeds in (SPLITS["original_test"],SPLITS["expanded_test"],(ROOT,range(236,240))):
        for seed in seeds:
            for case in cases(seed):
                files=[directory/f"{case}-{seed}-{arm}.json" for arm in ("native","rule")]
                if all(f.is_file() for f in files):
                    fixed.append(tuple(read(f) for f in files))
    native,rule=zip(*fixed)
    lines+=["","## Interpretation for the write-up","",
            "On shifted 238, the planner returned fenced Python to remeasure green, place red and release it. Its reply omitted the required `REGENERATE` token. CaP-X parsed the reply as `finish` and stopped before the pending carry with the stack incomplete. [Raw planner reply](generations/stale-238-learner-turn-1-b12af4216af6b30446a65e99f3555dcfbcf2847ba5cb6ccd0e4a5eef900ce81b.json) "
            "Uninterrupted native CaP-X instead made four automatic feedback calls and eventually stacked. "
            "This single lost success accounts for the lower success rate and most of the shorter mean duration in the fresh test. "
            "The paired learner and the camera rule took the same actions on these eight episodes. The conventional Q refits have three missing counterfactual paths each on this test.",
            "", f"Descriptively, across all {len(fixed)} disjoint held-out cases where the same fixed camera rule was evaluated, "
            f"native stacked in {sum(r['success'] for r in native)} at {mean(r['total_s'] for r in native):.1f} full seconds on average and "
            f"the rule stacked in {sum(r['success'] for r in rule)} at {mean(r['total_s'] for r in rule):.1f} seconds. "
            f"It made {sum(len(r['warnings']) for r in rule)} discretionary calls, rescuing "
            f"{sum(not n['success'] and r['success'] for n,r in fixed)} and losing {sum(n['success'] and not r['success'] for n,r in fixed)} native success. "
            "Report each cohort separately for learned policies. Earlier host storage delays are included in these means.",
            "", "[Uninterrupted native trajectory on 238](stale-238-native.json) · [Early FINISH trajectory](stale-238-learner.json) · [Pre-round data inventory](DATA.md)"]
    lines+=["","[Protocol](PROTOCOL.md) · [Frozen paired policy, training evidence and updates](freeze.json) · [Coverage](analysis.json) · [Provider and replay audit](study-provenance.json)"]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(summary)


if __name__=="__main__":
    main()
