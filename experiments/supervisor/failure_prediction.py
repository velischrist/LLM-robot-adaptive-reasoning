"""Predict a native block's physical result from the live motion and camera history."""
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .expanded_supervisor import ORIGINAL, ROOT, TRAIN, read

THRESHOLD = .8
NAMES = ("goto", "close", "open", "home", "previous_error", "attempted_grasp", "closed",
         "red_visible", "green_visible", "valid_hand", "opening", "red_hand_xy", "red_green_xy",
         "green_displacement", "postclose_horizontal", "postclose_projected_miss", "postclose_red_hand_xy")


def distance(a, b):
    return min(math.dist(a[:2], b[:2]) / .1, 2.) if a is not None and b is not None else 0.


class Evidence:
    def __init__(self):
        self.green_reference = None
        self.closed = False
        self.attempted = False

    def features(self, z):
        previous = z["previous_call"]["tool"]
        returned = z["previous_call_returned"]
        if previous in ("open_gripper","close_gripper"):
            self.closed = previous == "close_gripper" and returned is True
            self.attempted |= self.closed
        pending, grip = z["pending"], z["gripper"]
        tool = pending["tool"]
        red, green = [z["cubes"][c]["xyz"] if z["cubes"][c]["visible"] else None for c in ("red","green")]
        if self.green_reference is None and green is not None:
            self.green_reference = green
        hand = grip["xyz"] if grip["valid"] else None
        target = pending["xyz"] if pending["pose_args_valid"] and tool == "goto_pose" else None
        moving = self.closed and hand is not None and target is not None and distance(target,hand) >= .4
        projected = [red[i]+target[i]-hand[i] for i in (0,1)] if moving and red is not None else None
        return [tool=="goto_pose",tool=="close_gripper",tool=="open_gripper",tool=="home_pose",
                returned is False,self.attempted,self.closed,red is not None,green is not None,hand is not None,
                grip["opening"] if hand is not None else 0., distance(red,hand),distance(red,green),
                distance(green,self.green_reference),bool(moving),distance(projected,green),
                distance(red,hand) if self.closed else 0.]


class RiskPolicy:
    def __init__(self, frozen):
        assert tuple(frozen["features"]) == NAMES
        self.frozen = frozen
        self.evidence = Evidence()
        self.alarmed = False

    def score(self, z):
        x = self.evidence.features(z)
        logit = self.frozen["intercept"] + np.dot(self.frozen["slopes"], x)
        return float(expit(logit))

    def __call__(self, z):
        p = self.score(z)
        if not self.alarmed and self.evidence.attempted and p >= self.frozen["threshold"]:
            self.alarmed = True
            return "replan"
        return "continue"


def blocks_for(seed, case, directory):
    label = ROOT / "block-labels" / f"{case}-{seed}.json"
    path = directory / f"{case}-{seed}-continue.json"
    if not path.exists():
        return []
    raw, annotation = read(path), read(label)
    assert raw["initial_id"] == annotation["initial_id"] and raw["final_state"] == annotation["final_state"]
    decisions = raw["decisions"]
    assert sum(len(b["steps"]) for b in annotation["blocks"]) == len(decisions)
    memory = Evidence()
    output = []
    i = 0
    for b in annotation["blocks"]:
        features, attempted = [], []
        for _ in b["steps"]:
            features.append(memory.features(decisions[i]["observation"]))
            attempted.append(memory.attempted)
            i += 1
        output.append(dict(**b, x=features, attempted=attempted, episode_success=raw["success"], seed=seed, case=case))
    return output


def fit_risk(seeds=(*range(40,44), *TRAIN)):
    X, y, w = [], [], []
    used = []
    for seed in seeds:
        directory = ORIGINAL if seed < 44 else ROOT
        cases = [[b for b in blocks_for(seed, case, directory) if b["x"]] for case in ("ordinary","stale")]
        cases = [blocks for blocks in cases if blocks]
        if cases:
            used.append(seed)
        for blocks in cases:
            for b in blocks:
                n = len(b["x"])
                X.extend(b["x"])
                y.extend([1-b["stacked"]]*n)
                w.extend([1/(len(cases)*len(blocks)*n)]*n)
    X,y,w = np.array(X,float), np.array(y,float), np.array(w)
    def loss(beta):
        logit = beta[0] + X @ beta[1:]
        error = w*(expit(logit)-y)
        value = w @ (np.logaddexp(0.,logit)-y*logit) + .5 * (beta[1:] @ beta[1:])
        return value, np.r_[error.sum(), X.T @ error + beta[1:]]
    result = minimize(loss,np.zeros(X.shape[1]+1),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return dict(features=NAMES, intercept=float(result.x[0]), slopes=result.x[1:].tolist(), seeds=used,
                training_decisions=len(y), training_prevalence=float(np.average(y, weights=w)), threshold=THRESHOLD)
