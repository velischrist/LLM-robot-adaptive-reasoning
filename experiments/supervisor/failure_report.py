"""Evaluate early warnings on held-out native blocks, then compare observed interventions."""
from collections import Counter
from statistics import mean, median
import json

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .expanded_supervisor import ROOT, TEST, read
from .failure_prediction import RiskPolicy, blocks_for
from .pilot import save


def evaluate(model_file, report_file):
    model = read(ROOT/model_file)
    rows, labels, score, brier, base_brier, empty = [], [], [], [], [], 0
    matches, misses = [], []
    for seed in TEST:
        for case in ("ordinary","stale"):
            control = ROOT/f"{case}-{seed}-continue.json"
            if not control.exists():
                continue
            for b in blocks_for(seed,case,ROOT):
                if not b["steps"]:
                    empty += 1
                    continue
                ps = expit(model["intercept"] + np.asarray(b["x"]) @ model["slopes"])
                i = next((i for i,p in enumerate(ps) if b["attempted"][i] and p>=model["threshold"]), None)
                y = int(not b["stacked"])
                labels.append(y)
                score.append(float(max(ps)))
                brier.append(float(np.mean((ps-y)**2)))
                base_brier.append((model["training_prevalence"]-y)**2)
                rows.append(dict(seed=seed,case=case,block=b["block"],incomplete=bool(y),alarm=i is not None,
                                 episode_success=b["episode_success"],end_step=b["end_step"],
                                 decision_in_block=i+1 if i is not None else None, maximum_risk=float(max(ps)),
                                 alarm_probability=float(ps[i]) if i is not None else None,
                                 lead_steps=b["end_step"]-b["steps"][i] if i is not None else None))
            matched = None
            for name in ("risk","calibrated_risk","continue","revised","rule","fitted_q"):
                path = ROOT/f"{case}-{seed}-{name}.json"
                if not path.exists():
                    continue
                episode = read(path)
                policy = RiskPolicy(model)
                if all(policy(d["observation"])==d["choice"] for d in episode["decisions"]):
                    native=read(ROOT/f"{case}-{seed}-native.json")
                    matched=dict(seed=seed,case=case,source=name,success=episode["success"],native=native["success"])
                    break
            if matched is None:
                misses.append([seed,case])
            else:
                matches.append(matched)
    counts=Counter((r["incomplete"],r["alarm"]) for r in rows)
    tp,fp,fn,tn=[counts[k] for k in ((True,True),(False,True),(True,False),(False,False))]
    div=lambda a,b: a/b if b else None
    lead=[r["lead_steps"] for r in rows if r["incomplete"] and r["alarm"]]
    npos=sum(labels)
    ranks=rankdata(score) if rows else []
    auc=div(sum(v for v,y in zip(ranks,labels) if y)-npos*(npos+1)/2,npos*(len(rows)-npos))
    result=dict(nonempty_blocks=len(rows),blocks_without_motion=empty,TP=tp,FP=fp,FN=fn,TN=tn,
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),median_true_lead_steps=median(lead) if lead else None,
                brier=mean(brier) if rows else None,constant_brier=mean(base_brier) if rows else None,
                auc_max_block_score=auc, incomplete_blocks_eventually_stacked=sum(r["incomplete"] and r["episode_success"] for r in rows),
                alarms_on_incomplete_blocks_eventually_stacked=sum(r["incomplete"] and r["alarm"] and r["episode_success"] for r in rows),
                blocks=rows,physical_matches=matches,unobserved=misses)
    save(ROOT/report_file,result)
    return result


def display(x):
    return "undefined" if x is None else f"{x:.3f}"


def main():
    r=evaluate("risk-freeze.json","failure-analysis.json")
    calibrated=evaluate("calibrated-risk-freeze.json","calibrated-failure-analysis.json")
    model=read(ROOT/"risk-freeze.json")
    lines=["# Can we predict an incomplete CaP-X block before native feedback?", "",
           f"The frozen risk model learned from {len(model['seeds'])} training layouts and {model['training_decisions']} pre-motion observations. "
           f"The test contained {r['nonempty_blocks']} native blocks with at least one decision and {r['blocks_without_motion']} blocks without a decision. "
           "Labels are the physical stack at the next automatic feedback boundary or simulator termination under Continue. A program can intentionally do only part of the task.","",
           "| Held-out native block | Alarm before exit | No alarm |","|---|---:|---:|",
           f"| Stack incomplete | {r['TP']} | {r['FN']} |",f"| Stack complete | {r['FP']} | {r['TN']} |","",
           f"Alarm precision was {display(r['precision'])} and recall was {display(r['recall'])} at the prespecified 0.80 threshold. "
           f"Median lead for a true alarm was {r['median_true_lead_steps'] if r['median_true_lead_steps'] is not None else 'unavailable'} simulator steps. "
           f"Mean within-block Brier score was {display(r['brier'])} versus {display(r['constant_brier'])} for a constant trained on the same layouts (lower is better). "
           f"Ranking blocks by maximum predicted risk gave AUROC {display(r['auc_max_block_score'])}.","",
           f"Native later finished the stack in episodes containing {r['incomplete_blocks_eventually_stacked']} of the {r['TP']+r['FN']} incomplete blocks. "
           f"{r['alarms_on_incomplete_blocks_eventually_stacked']} true alarms occurred in such episodes. These are counts of blocks. "
           "A true early warning in a recoverable episode may still save time, but the early feedback call must earn its cost.",""]
    matches=r["physical_matches"]
    lines += [f"The risk policy's full sequence of actions matched an executed trajectory in {len(matches)} cases, with "
              f"{sum(x['success'] for x in matches)} stacks versus {sum(x['native'] for x in matches)} for native on that subset. "
              f"{len(r['unobserved'])} evaluated cases have no matching complete path. Exact path reuse establishes an endpoint only. "
              "The [timed study](RESULTS.md) reports paired times on layouts where both risk episodes ran.",
              "","See the [prospective design](FAILURE_PREDICTION.md), [frozen model](risk-freeze.json), and [block-level results](failure-analysis.json)."]
    c=read(ROOT/"calibrated-risk-freeze.json")
    lines += ["","## Training-calibrated threshold","",
              f"The prespecified 0.80 threshold gave no training alarms. A leave-one-training-layout-out comparison selected {c['threshold']:.3f}. "
              f"It flagged {c['cv_true_alarms']}/{c['cv_incomplete']} incomplete blocks and {c['cv_false_alarms']}/{c['cv_complete']} stacked blocks in training folds. "
              f"On test it flagged {calibrated['TP']}/{calibrated['TP']+calibrated['FN']} incomplete blocks and {calibrated['FP']}/{calibrated['FP']+calibrated['TN']} stacked blocks. "
              f"Its precision was {display(calibrated['precision'])} and its recall was {display(calibrated['recall'])}. "
              f"{len(calibrated['physical_matches'])} complete test trajectories matched this policy. "
              f"{len(calibrated['unobserved'])} cases lacked an observed complete path.",
              "", "See the [training-only threshold selection](FAILURE_THRESHOLD.md) and [calibrated test data](calibrated-failure-analysis.json)."]
    (ROOT/"FAILURE_RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k not in ("blocks","physical_matches","unobserved")}))


if __name__=="__main__":
    main()
