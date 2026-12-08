"""Estimate the value of one early native Replan on a matched carry history."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .camera_rule import CameraRule
from .sequential_study import TransportObservation
from .transport_learning import T_REF

ROOT = Path(__file__).with_name("expanded_results")
ORIGINAL = Path(__file__).with_name("sequential_results")
TRAIN = tuple(range(44, 54))
TEST = tuple(range(220, 236))
EVENTS = ("stale_target", "retry_aligned", "retry_miss", "retry_occluded")


class Opportunity:
    def __init__(self):
        self.target = CameraRule()
        self.carry = TransportObservation()
        self.n_carries = 0
        self.event = None
        self.index = -1

    def observe(self, z):
        self.index += 1
        if self.event is not None:
            return None
        stale = self.target(z) == "replan"
        symbol = self.carry.symbol(z)
        if symbol is not None:
            self.n_carries += 1
        if stale:
            kind = EVENTS[0]
        elif symbol is not None and self.n_carries >= 2:
            kind = EVENTS[1 + symbol]
        else:
            return None
        self.event = {"kind": kind, "index": self.index}
        return kind


def read(path):
    return json.loads(path.read_text())


def pair(control, alternative, *, historical=False):
    detector = Opportunity()
    for d in control["decisions"]:
        if detector.observe(d["observation"]) is not None:
            break
    if detector.event is None:
        return None
    i, kind = detector.event["index"], detector.event["kind"]
    if i >= len(alternative["decisions"]):
        return None
    actions = [d["choice"] for d in alternative["decisions"]]
    if [j for j, a in enumerate(actions) if a == "replan"] != [i]:
        return None
    assert all(d["choice"] == "continue" for d in control["decisions"])
    assert control["initial_id"] == alternative["initial_id"] and control["start"] == alternative["start"]
    if historical:
        a = next((w for w in control["carries"] if w["index"] == i), None)
        b = next((w for w in alternative["carries"] if w["index"] == i), None)
        if a is None or a != b:
            return None
    else:
        assert control["event_witness"] == alternative["event_witness"]
        assert control["event_witness"]["kind"] == kind and control["event_witness"]["index"] == i
    duration = [sum(d["charged_s"] for d in e["decisions"][i:]) for e in (control, alternative)]
    ds = int(alternative["success"]) - int(control["success"])
    dt = duration[1] - duration[0]
    return dict(seed=control["seed"], case=control["case"], program=sha256(control["initial_program"].encode()).hexdigest(),
                kind=kind, decision=i+1, delta_success=ds, delta_seconds=dt, advantage=ds-.1*dt/T_REF)


def fit():
    rows = []
    for directory, seeds, arm in [(ORIGINAL, range(40,44), "first"), (ROOT, TRAIN, "probe")]:
        for seed in seeds:
            for case in ("ordinary", "stale"):
                left, right = [directory / f"{case}-{seed}-{name}.json" for name in ("continue",arm)]
                if left.exists() and right.exists():
                    row = pair(read(left), read(right), historical=(directory == ORIGINAL))
                    if row is not None:
                        rows.append(row)
    return dict(decisions=estimate(rows), training_pairs=rows)


def estimate(rows):
    """Estimate one action per observable event, weighting each program equally."""
    decisions = {}
    for kind in EVENTS:
        by_program = {}
        for row in rows:
            if row["kind"] == kind:
                by_program.setdefault(row["program"], []).append(row["advantage"])
        values = [mean(values) for values in by_program.values()]
        avg = mean(values) if values else None
        prior = "replan" if kind == "stale_target" else "continue"
        supported = len(values) >= 3 and sum(x*avg > 0 for x in values) > len(values)/2
        action = ("replan" if avg > 0 else "continue") if supported else prior
        decisions[kind] = dict(programs=len(values), mean_advantage=avg, supported=supported, prior=prior, action=action)
    return decisions
