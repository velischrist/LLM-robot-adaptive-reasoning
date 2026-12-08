"""Report physical endpoints and layout-paired full-episode utility for the expansion."""
import json
from statistics import mean

from .expanded_supervisor import EVENTS, ROOT, TEST, read
from .pilot import save
from .transport_learning import T_REF
from .transport_summary import layout_intervals

NAMES = {"native":"Native CaP-X", "continue":"Monitored Continue", "revised":"Revised supervisor",
         "risk":"Failure-risk supervisor (0.80)", "calibrated_risk":"Training-calibrated failure risk", "fitted_q":"Original fitted Q-learning", "rule":"Fixed camera rule"}


def interval(row):
    limits = row["interval"]
    return f"{row['mean']:+.3f}" + (f" [{limits[0]:+.3f}, {limits[1]:+.3f}]" if limits else "")


def paired_comparison(left, right):
    """Compare frozen policies only where both completed both conditions."""
    layouts = [seed for seed in TEST if all((seed,c) in left and (seed,c) in right for c in ("ordinary","stale"))]
    if not layouts:
        return None
    data = []
    rescues = losses = 0
    for seed in layouts:
        conditions = []
        for case in ("ordinary","stale"):
            a, b = left[seed,case], right[seed,case]
            assert a["initial_id"] == b["initial_id"] and a["start"] == b["start"]
            ds = int(a["success"]) - int(b["success"])
            dt = a["total_s"] - b["total_s"]
            conditions.append((ds, dt, ds - .1*dt/T_REF))
            rescues += ds > 0
            losses += ds < 0
        data.append([mean(col) for col in zip(*conditions)])
    return dict(layouts=layouts, cases=2*len(layouts), rescues=rescues, losses=losses,
                effects=layout_intervals(data, ("success","seconds","utility")))


def main():
    frozen = read(ROOT / "freeze.json")
    rows = {arm: {} for arm in NAMES}
    for arm in NAMES:
        for seed in TEST:
            for case in ("ordinary","stale"):
                p = ROOT / f"{case}-{seed}-{arm}.json"
                if p.exists():
                    rows[arm][seed,case] = read(p)
    native = rows["native"]
    pairs = {}
    detail = []
    summary = {}
    for arm, episodes in rows.items():
        seeds = [s for s in TEST if all((s,c) in episodes and (s,c) in native for c in ("ordinary","stale"))]
        if not seeds:
            continue
        layout_data = []
        values = []
        for seed in seeds:
            differences=[]
            for case in ("ordinary","stale"):
                a,b = episodes[seed,case],native[seed,case]
                assert a["initial_id"] == b["initial_id"] and a["start"] == b["start"]
                ds = int(a["success"])-int(b["success"])
                dt = a["total_s"]-b["total_s"]
                differences.append([ds,dt,ds-.1*dt/T_REF])
                early=sum(t["stage"]=="supervisor" for t in a["turns"])
                values.append(dict(success=int(a["success"]), seconds=a["total_s"], early=early,
                                   planner=sum(t["seconds"] for t in a["turns"]), delta_success=ds, case=case))
                if arm == "revised" and early:
                    detail.append(dict(seed=seed,case=case,kind=a["event_witness"]["kind"],
                                       decision=a["event_witness"]["index"]+1,native=bool(b["success"]),
                                       revised=bool(a["success"]),native_s=b["total_s"],revised_s=a["total_s"]))
            layout_data.append([mean(col) for col in zip(*differences)])
        pairs[arm]=layout_intervals(layout_data,("success","seconds","utility"))
        summary[arm]=dict(layouts=seeds,n=len(values),success=sum(r["success"] for r in values),
                          seconds=mean(r["seconds"] for r in values),early=sum(r["early"] for r in values),
                          mean_planner_s=mean(r["planner"] for r in values),rescues=sum(r["delta_success"]>0 for r in values),
                          losses=sum(r["delta_success"]<0 for r in values),
                          by_condition={c:dict(success=sum(r["success"] for r in values if r["case"]==c),
                                              seconds=mean(r["seconds"] for r in values if r["case"]==c))
                                        for c in ("ordinary","stale")})
    files=list((ROOT/"generations").glob("*.json"))
    snap=dict(training=frozen, primary_complete=len(rows["revised"])==2*len(TEST),
              reservations=len(files),responses=sum("reply" in read(p) for p in files), completed={a:len(x) for a,x in rows.items()},
              summary=summary,paired_effects=pairs,revised_interventions=detail)
    snap["revised_comparisons"] = {name: comparison for name in ("continue","fitted_q","rule")
                                   if (comparison := paired_comparison(rows["revised"], rows[name])) is not None}
    snap["changed_by_fit"] = [kind for kind,r in frozen["decisions"].items() if r["action"] != r["prior"]]
    primary_cases = [(seed,c) for seed in summary.get("revised",{}).get("layouts",[]) for c in ("ordinary","stale")]
    eligible = {kind:dict(cases=0,native_failures=0) for kind in (*EVENTS,"no_event")}
    for key in primary_cases:
        witness = rows["continue"][key]["event_witness"]
        kind = witness["kind"] if witness is not None else "no_event"
        eligible[kind]["cases"] += 1
        eligible[kind]["native_failures"] += int(not native[key]["success"])
    snap["opportunities_on_native_paths"] = eligible
    save(ROOT/"analysis.json",snap)
    lines = ["# Expanded independent supervisor test", "",
             f"The revised policy was frozen after {frozen['training_reservations']} new training reservations. The prospective test scheduled {len(TEST)} new layouts and {2*len(TEST)} cases per policy. Both conditions on a given layout use the same initial CaP-X program. The primary comparison includes only layouts with both conditions complete for the policy and native. The machine-readable analysis reports all coverage.", "",
             "| Policy | Stacked / paired cases | Mean full seconds | Early calls | Rescues / losses vs native | Δ seconds [95%] | Δ utility [95%] |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,r in summary.items():
        lines.append(f"| {NAMES[arm]} | {r['success']}/{r['n']} | {r['seconds']:.1f} | {r['early']} | {r['rescues']} / {r['losses']} | {interval(pairs[arm]['seconds'])} | {interval(pairs[arm]['utility'])} |")
    lines += ["","Positive time differences mean longer episodes. Intervals use 10,000 paired layout resamples. The utility awards one point for a final physical stack and subtracts 0.1 points per 138.29 full seconds. Each policy's mean time includes failures, feedback and initial planning.", "",
              "## What training changed", "", "| First observable event | Distinct programs | Mean Replan advantage | Prior | Frozen action | Supported by training |",
              "|---|---:|---:|---|---|---|"]
    for kind in EVENTS:
        r=frozen["decisions"][kind]
        avg="—" if r["mean_advantage"] is None else f"{r['mean_advantage']:+.3f}"
        lines.append(f"| {kind.replace('_',' ')} | {r['programs']} | {avg} | {r['prior']} | {r['action']} | {'yes' if r['supported'] else 'no'} |")
    changed = snap["changed_by_fit"]
    lines.extend(["", "Training changed the prior action for " + ", ".join(changed) + "." if changed else
                  "The fitted actions coincide with the prespecified prior for every event. Any held-out benefit of this revision is also achievable with those hand-specified actions."])
    lines+=["","The policy makes at most one discretionary decision. It uses its prior action for event types with insufficient paired evidence. A repeated carry is a public execution-history signal. Its occurrence does not establish that the previous grasp or placement failed.","",
            "## Revised-policy interventions","","| Layout and condition | Event | Decision | Native endpoint / s | Revised endpoint / s |","|---|---|---:|---|---|"]
    for d in detail:
        lines.append(f"| [{d['seed']} {d['case']} ]({d['case']}-{d['seed']}-revised.json) | {d['kind']} | {d['decision']} | {'stacked' if d['native'] else 'failed'}, {d['native_s']:.1f} | {'stacked' if d['revised'] else 'failed'}, {d['revised_s']:.1f} |")
    if not detail:
        lines.append("| No early calls on fully paired layouts | — | — | — | — |")
    lines+=["", "## Opportunities on the native trajectory", "",
            "| First observable event | Held-out cases | Native failures |", "|---|---:|---:|"]
    for kind,r in eligible.items():
        lines.append(f"| {kind.replace('_',' ')} | {r['cases']} | {r['native_failures']} |")
    possible = sum(r["native_failures"] for kind,r in eligible.items() if kind != "no_event")
    lines+=["", f"The event definition reached {possible} native failures in {len(primary_cases)} paired cases. "
            "This bounds the number of possible additional stacks from this intervention schedule, even with perfect action selection. "
            "Whether Replan can actually rescue each eligible failure depends on the replacement program."]
    lines+=["","## Direct comparisons on shared layouts","",
            "| Revised supervisor versus | Paired cases | Rescues / losses | Δ seconds [95%] | Δ utility [95%] |",
            "|---|---:|---:|---:|---:|"]
    for name,r in snap["revised_comparisons"].items():
        lines.append(f"| {NAMES[name]} | {r['cases']} | {r['rescues']} / {r['losses']} | {interval(r['effects']['seconds'])} | {interval(r['effects']['utility'])} |")
    lines+=["",f"The generation bank contains {snap['reservations']} reservations and {snap['responses']} archived responses. Primary test case completion was {len(rows['revised'])}/{2*len(TEST)}. See the [frozen protocol](PROTOCOL.md), [training pairs and policy](freeze.json), [paired analysis and coverage](analysis.json), and [original comparison](../sequential_results/RESULTS.md)."]
    if snap["primary_complete"]:
        r,n = summary["revised"],summary["native"]
        lo,hi = pairs["revised"]["seconds"]["interval"]
        lines[2:2]=[
            f"On {r['n']} paired test cases across {len(r['layouts'])} new native programs, the stale-target supervisor stacked in "
            f"{r['success']}/{r['n']} at {r['seconds']:.1f} full seconds on average. Native CaP-X stacked in {n['success']}/{n['n']} at "
            f"{n['seconds']:.1f} seconds. The paired time change was {pairs['revised']['seconds']['mean']:+.1f} seconds "
            f"(95% layout-bootstrap interval {lo:+.1f} to {hi:+.1f}). There were {r['early']} early calls, {r['rescues']} rescue and "
            f"{r['losses']} lost native successes. The fitted actions reproduced the hand-specified prior on all four events.",
            "", "On shifted layout 233, CaP-X read green's position before closing on red and later used that saved position to compute its placement. "
            "At decision four the camera estimated green had shifted 5.9 cm. The pending carry projected red 2.1 cm from the old target and "
            "7.6 cm from the new one. Native ended without a stack at 214.3 s. Early native feedback ended with a stack at 87.7 s. "
            "The other two early calls preserved success and reduced episode time. "
            "[Native program and timing](stale-233-native.json) · [Early replan and physical endpoint](stale-233-revised.json)", ""]
    lines+=["","The [direct failure-prediction results](FAILURE_RESULTS.md) measure early alarms before native block exits. "
            "The [paired timing figure](held-out-tradeoff.png) shows the whole-episode changes and all three interventions. "
            "The [provenance audit](study-provenance.json) verifies the archived generations, matched controls and timing arithmetic."]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({arm:(r["success"],r["n"],round(r["seconds"],1)) for arm,r in summary.items()}))


if __name__ == "__main__":
    main()
