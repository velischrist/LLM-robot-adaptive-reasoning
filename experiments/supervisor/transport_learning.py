"""Fit three binary transport policies from recorded pre-motion transitions."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).with_name("sequential_results")
METHODS = ("fitted_q", "qmdp", "fib")
T_REF = 138.29
HORIZON = 8


def load_training(seeds):
    paths = []
    for seed in seeds:
        for case in ("ordinary", "stale"):
            for arm, skip in (("continue", 0), ("first", 0), ("twice", 1)):
                path = ROOT / f"{case}-{seed}-{arm}.json"
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                if len(row["carries"]) > skip:
                    paths.append(training_path(row, skip, arm == "continue"))
    return paths


def training_path(row, skip, base):
    """Keep the observed prefix for filtering and fit only from the fork onward."""
    carries = row["carries"]
    seq = []
    for i, current in enumerate(carries):
        begin = current["index"]
        end = carries[i+1]["index"] if i+1 < len(carries) else len(row["decisions"])
        decisions = row["decisions"][begin:end]
        assert all(d["choice"] == "continue" for d in decisions[1:])
        dt = sum(d["charged_s"] for d in decisions)
        seq.append((current["symbol"], int(decisions[0]["choice"] == "replan"), dt))
    return row["seed"], seq, int(row["success"]), skip, base


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def factorized_emissions(counts, factors):
    """Estimate categorical marginals with half-counts, then form the joint emission."""
    probability = np.ones_like(counts)
    for ids in factors.T:
        marginal = np.array([np.bincount(ids, weights=row, minlength=ids.max()+1) for row in counts])
        probability *= normalize(marginal + .5)[:,ids]
    return probability


def fit_model(paths, *, factors=None, mode_levels=(1,4)):
    # Modes are latent. Initialize them with opposite observation preferences.
    # States 0 and 1 continue; transition destinations 2 and 3 terminate.
    prior = np.full(2, .5)
    obs = np.array([[.75,.15,.1],[.15,.75,.1]])
    if factors is not None:
        # Break mode symmetry using the agreement factor only. Fit emissions by EM below.
        # The rich fields initialize with consistent/aims-at-old and the simple field with matches/changed.
        obs = normalize(np.where(factors[:, -1][None,:] == np.array(mode_levels)[:,None], 3., 1.))
    trans = np.full((2,2,2,4), .25)  # first/later carry, action, current mode, destination
    for _ in range(60):
        start_counts = np.ones(2)
        obs_counts = np.full(obs.shape, .5 if factors is None else 0.)
        t_counts = np.full_like(trans, .35)
        times = np.zeros((2,2,2))
        weights = np.zeros_like(times)
        for seed, seq, success, skip, base in paths:
            n = len(seq)
            fwd = np.empty((n,2))
            back = np.ones((n,2))
            for i, (o, act, dt) in enumerate(seq):
                if i == 0:
                    pred = prior
                else:
                    prev_phase = int(i > 1)
                    prev_act = seq[i-1][1]
                    pred = fwd[i-1] @ trans[prev_phase,prev_act,:,:2]
                fwd[i] = normalize(pred * obs[:,o])
            back[-1] = trans[int(n > 1),seq[-1][1],:,2+success]
            for i in reversed(range(n-1)):
                p, act = int(i > 0), seq[i][1]
                back[i] = normalize(trans[p,act,:,:2] @ (obs[:,seq[i+1][0]] * back[i+1]))
            posterior = normalize(fwd * back)
            if base:
                start_counts += posterior[0]
            for i in range(skip,n):
                o, act, dt = seq[i]
                p = int(i > 0)
                # The initial observation is shared across branches.
                if i > skip or base:
                    obs_counts[:,o] += posterior[i]
                weights[p,act] += posterior[i]
                times[p,act] += posterior[i] * dt
                if i == n-1:
                    t_counts[p,act,:,2+success] += posterior[i]
                else:
                    joint = fwd[i,:,None] * trans[p,act,:,:2] * (obs[:,seq[i+1][0]] * back[i+1])
                    t_counts[p,act,:,:2] += joint / joint.sum()
        prior, trans = normalize(start_counts), normalize(t_counts)
        obs = normalize(obs_counts) if factors is None else factorized_emissions(obs_counts, factors)
    pooled = times.sum() / weights.sum()
    seconds = (times + 2 * pooled) / (weights + 2)
    return prior, obs, trans, seconds


def beliefs(seq, prior, obs, trans):
    pred = prior
    for i, (o, act, dt) in enumerate(seq):
        b = normalize(pred * obs[:,o])
        yield b
        pred = b @ trans[int(i>0),act,:,:2]


def features(b, p):
    return np.array([1., b[1], p, p*b[1]])


def fit(paths, penalty, *, objective="additive", factors=None, pool_support=False, dynamics=None):
    if objective not in ("additive", "discounted_success") or penalty < 0:
        raise ValueError("Invalid training objective or time penalty")
    prior, obs, trans, seconds = fit_model(paths, factors=factors) if dynamics is None else dynamics
    n_symbols = obs.shape[1]
    direct = None
    if factors is not None:
        # One coefficient per non-reference level, shared across every joint observation.
        direct = np.column_stack([ids == v for ids in factors.T for v in range(1,ids.max()+1)])
    support_id = factors[:,-1] if pool_support else np.arange(n_symbols)
    def basis(b, phase, symbol):
        x = features(b,phase)
        return x if direct is None else np.r_[x, direct[symbol]]
    groups = {}
    replay = []
    for seed, seq, success, skip, _ in paths:
        filtered = list(beliefs(seq, prior, obs, trans))
        for i in range(skip,len(seq)):
            o, act, dt = seq[i]
            p = int(i > 0)
            groups.setdefault((p,support_id[o],act),set()).add(seed)
            terminal = i+1 == len(seq)
            task = success if terminal else 0
            cost = penalty * dt / T_REF
            discount = float(np.exp(-cost)) if objective == "discounted_success" else 1.
            reward = discount * task if objective == "discounted_success" else task - cost
            replay.append((basis(filtered[i],p,o),act,reward,discount,
                           None if terminal else basis(filtered[i+1],1,seq[i+1][0]), None if terminal else seq[i+1][0]))
    supported = np.array([[all(len(groups.get((p,support_id[o],a),())) >= 2 for a in range(2))
                           for o in range(n_symbols)] for p in range(2)])
    width = 4 if direct is None else 4+direct.shape[1]
    coef = np.zeros((2,width))
    for _ in range(HORIZON):
        new = np.zeros_like(coef)
        for a in range(2):
            rows = [(x,r,d,xn,on) for x,act,r,d,xn,on in replay if act == a]
            if not rows:
                continue
            x = np.array([r[0] for r in rows])
            y = np.array([r + (0 if xn is None else d*np.max((coef @ xn)[:2 if supported[1,on] else 1]))
                          for _,r,d,xn,on in rows])
            new[a] = np.linalg.solve(x.T@x + np.diag([.01]+[1.]*(width-1)), x.T@y)
        coef = new
    cost = penalty * seconds / T_REF
    if objective == "discounted_success":
        # Model-based backups use the fitted mean duration for each mode and action.
        model_discount = np.exp(-cost)
        reward = model_discount * trans[:,:,:,3]
    else:
        model_discount = 1.
        reward = trans[:,:,:,3] - cost
    tables = {}
    for method in ("qmdp","fib"):
        alpha = np.zeros_like(reward)
        for _ in range(HORIZON):
            continuation = trans[:,:,:,:2]
            if method == "qmdp":
                # In the clairvoyant backup modes are revealed on the next step.
                future = continuation @ alpha[1].max(axis=0)
            else:
                future = np.zeros_like(reward)
                for o in range(n_symbols):
                    by_action = (continuation * obs[:,o]) @ alpha[1].T
                    future += by_action.max(axis=-1)
            alpha = reward + model_discount * future
        tables[method] = alpha.tolist()
    return dict(**({"field_features":direct.astype(int).tolist()} if direct is not None else {}),
                **({"objective": objective} if objective != "additive" else {}),
                penalty=penalty,prior=prior.tolist(),obs=obs.tolist(),trans=trans.tolist(),seconds=seconds.tolist(),
                supported=supported.tolist(),coef=coef.tolist(),**tables)


def predictive_check(paths):
    """Leave one training layout out. Predict the next public observation or terminal outcome."""
    scores = []
    for held in sorted({p[0] for p in paths}):
        train = [p for p in paths if p[0] != held]
        if not train:
            continue
        prior, obs, trans, _ = fit_model(train)
        counts = np.full((2,2,5),.5)
        for _, seq, success, skip, _ in train:
            for i in range(skip,len(seq)):
                target = seq[i+1][0] if i+1 < len(seq) else 3+success
                counts[int(i>0),seq[i][1],target] += 1
        baseline = normalize(counts)
        logs = []
        for seed, seq, success, skip, _ in paths:
            if seed != held:
                continue
            for i,b in enumerate(beliefs(seq, prior, obs, trans)):
                if i < skip:
                    continue
                p,act = int(i>0),seq[i][1]
                next_state = b @ trans[p,act]
                pred = np.r_[next_state[:2] @ obs, next_state[2:]]
                target = seq[i+1][0] if i+1 < len(seq) else 3+success
                logs.append([-np.log(pred[target]),-np.log(baseline[p,act,target])])
        scores.append(dict(seed=held,n=len(logs),hidden_nll=float(np.mean(logs,axis=0)[0]),
                           phase_action_nll=float(np.mean(logs,axis=0)[1])))
    return scores


class Policy:
    def __init__(self, model, method, *, margin=0., max_replans=None):
        if margin < 0 or (max_replans is not None and max_replans < 0):
            raise ValueError("Replan margin and call cap must be nonnegative")
        self.margin = margin
        self.max_replans = max_replans
        self.replans = 0
        self.model = model
        self.method = method
        self.pred = np.array(model["prior"])
        self.later = False

    def __call__(self, symbol):
        p = int(self.later)
        b = normalize(self.pred * np.asarray(self.model["obs"])[:,symbol])
        if self.method == "fitted_q":
            x = features(b,p)
            if "field_features" in self.model:
                x = np.r_[x, self.model["field_features"][symbol]]
            q = np.asarray(self.model["coef"]) @ x
        else:
            q = np.asarray(self.model[self.method])[p] @ b
        self.advantage = float(q[1] - q[0])
        allowed = self.max_replans is None or self.replans < self.max_replans
        a = int(allowed and self.model["supported"][p][symbol] and self.advantage > self.margin)
        self.replans += a
        self.pred = b @ np.asarray(self.model["trans"])[p,a,:,:2]
        self.later = True
        return ("continue","replan")[a]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if any(s >= 100 for s in args.seeds):
        parser.error("Fit only on training seeds")
    paths = load_training(args.seeds)
    if not paths:
        raise ValueError("No complete training trajectories")
    (ROOT / "training_predictions.json").write_text(json.dumps(predictive_check(paths),indent=2)+"\n")
    models = {str(lam):fit(paths,lam) for lam in (0.,.1,.5)}
    print(f"Fitted on {len(paths)} trajectories across {len(set(x[0] for x in paths))} layouts")
    (ROOT / "policies.json").write_text(json.dumps(models,indent=2)+"\n")
