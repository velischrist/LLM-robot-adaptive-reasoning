"""Choose an alarm threshold entirely from out-of-layout training predictions."""
from hashlib import sha256
import numpy as np
from scipy.special import expit
from .expanded_supervisor import ORIGINAL, ROOT, read
from .failure_prediction import blocks_for, fit_risk
from .pilot import save


def calibrate():
    path = ROOT/"calibrated-risk-freeze.json"
    if path.exists():
        return read(path)
    model = read(ROOT/"risk-freeze.json")
    scores=[]
    for seed in model["seeds"]:
        fold=fit_risk([s for s in model["seeds"] if s!=seed])
        for case in ("ordinary","stale"):
            for b in blocks_for(seed,case,ORIGINAL if seed<44 else ROOT):
                if not b["x"]:
                    continue
                ps=expit(fold["intercept"] + np.asarray(b["x"])@fold["slopes"])
                maximum=max((p for p,attempted in zip(ps,b["attempted"]) if attempted),default=0.)
                scores.append((maximum, b["stacked"]))
    candidates=[]
    n_success=sum(stacked for _,stacked in scores)
    for t in [i/1000 for i in range(350,901,25)]+[1.]:
        tp=sum(risk>=t and not stacked for risk,stacked in scores)
        fp=sum(risk>=t and stacked for risk,stacked in scores)
        if fp <= .10*n_success:
            candidates.append((tp,-fp,t))
    tp, neg_fp, t = max(candidates)
    result = dict(model, threshold=t, cv_incomplete=len(scores)-n_success, cv_complete=n_success,
                  cv_true_alarms=int(tp), cv_false_alarms=int(-neg_fp),
                  calibration_design_sha256=sha256((ROOT/"FAILURE_THRESHOLD.md").read_bytes()).hexdigest())
    save(path,result)
    return result


if __name__ == "__main__":
    m=calibrate()
    print({k:m[k] for k in ("threshold","cv_incomplete","cv_complete","cv_true_alarms","cv_false_alarms")})
