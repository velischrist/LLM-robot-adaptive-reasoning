"""Run the preregistered training and test expansion, resuming archived episodes."""
from hashlib import sha256
from pathlib import Path
import fcntl

from . import binary_comparison as batch
from .camera_rule import CameraRule
from .checkpoint import physics_state
from .expanded_supervisor import ORIGINAL, ROOT, TEST, TRAIN, Opportunity, fit, read
from .opportunity_pilot import StudyBudget
from .pilot import save
from .sequential_study import StudyArm, TransportObservation
from .transport_learning import Policy


def controller(arm, frozen):
    if arm in ("risk","calibrated_risk"):
        from .failure_prediction import RiskPolicy
        return RiskPolicy(frozen)
    if arm == "rule":
        return CameraRule()
    if arm == "fitted_q":
        learner = Policy(read(ORIGINAL / "policies.json")["0.1"], arm)
        detector = TransportObservation()
        def decide(z):
            symbol = detector.symbol(z)
            return "continue" if symbol is None else learner(symbol)
        return decide
    detector = Opportunity()
    def decide(z):
        event = detector.observe(z)
        if event is None or arm == "continue":
            return "continue"
        return "replan" if arm == "probe" else frozen["decisions"][event]["action"]
    return decide


class ExpandedArm(StudyArm):
    output = ROOT

    def __init__(self, case, seed, arm, reference, frozen):
        super().__init__(case, seed, arm, reference)
        self.public_policy = controller(arm, frozen)
        self.detector = Opportunity()
        self.event_witness = None
        self.reference_name = reference

    def decide(self, z, low, tape, counts, credit):
        event = self.detector.observe(z)
        if event is not None:
            self.event_witness = dict(**self.detector.event, state=physics_state(low), step=low._sim_step_count,
                                      image=sha256(self.rgb.tobytes()).hexdigest(), pending=z["pending"], counts=dict(counts))
            if self.agree and "event_witness" in self.source:
                assert self.source["event_witness"] == self.event_witness
        return super().decide(z, low, tape, counts, credit)

    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        row.update(event_witness=self.event_witness, reference=self.reference_name)


def output(case, seed, arm):
    return ROOT / f"{case}-{seed}-{arm}.json"


def run(case, seed, arm, limit, frozen=None, candidates=()):
    if output(case, seed, arm).exists():
        return
    fork = None
    if arm != "native":
        reference, longest = "native", -1
        for other in candidates:
            path = output(case, seed, other)
            if not path.exists():
                continue
            decisions = read(path)["decisions"]
            choose = controller(arm, frozen)
            length = next((i for i,d in enumerate(decisions) if choose(d["observation"]) != d["choice"]),len(decisions))
            if length > longest:
                reference, longest = other, length
            if length == len(decisions):
                reference = other
                break
        fork = ExpandedArm(case, seed, arm, reference, frozen)
    batch.episode(case, seed, arm, limit, archive=ROOT, fork=fork)


def cases(seed):
    return ("ordinary","stale") if seed % 2 == 0 else ("stale","ordinary")


def count():
    return sum(1 for _ in (ROOT / "generations").glob("*.json"))


def train_and_freeze():
    path = ROOT / "freeze.json"
    if path.exists():
        return read(path)
    started = ROOT / "training-layouts.json"
    seeds = read(started) if started.exists() else []
    try:
        for seed in TRAIN:
            if seed not in seeds:
                if 100-count() < 10:
                    break
                seeds.append(seed)
                save(started, seeds)
            for case in cases(seed):
                run(case,seed,"native",100)
                run(case,seed,"continue",100)
                if read(output(case,seed,"continue"))["event_witness"] is not None:
                    run(case,seed,"probe",100,candidates=("continue",))
    except StudyBudget:
        print("Training reservation ceiling reached", flush=True)
    frozen = fit()
    frozen.update(training_seeds=seeds, training_reservations=count(),
                  original_fitted_q_sha256=sha256((ORIGINAL / "policies.json").read_bytes()).hexdigest(),
                  protocol_sha256=sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest())
    save(path,frozen)
    print("FROZEN", frozen["decisions"], flush=True)
    return frozen


def freeze_risk():
    from .block_labels import collect
    from .failure_prediction import fit_risk
    path = ROOT / "risk-freeze.json"
    if path.exists():
        return read(path)
    collect("train")
    model = fit_risk()
    model["design_sha256"] = sha256((ROOT/"FAILURE_PREDICTION.md").read_bytes()).hexdigest()
    save(path,model)
    print("RISK FROZEN", model["seeds"], model["training_decisions"], flush=True)
    return model


def main():
    with (ROOT / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = train_and_freeze()
        assert sha256((ORIGINAL / "policies.json").read_bytes()).hexdigest() == frozen["original_fitted_q_sha256"]
        assert sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest() == frozen["protocol_sha256"]
        risk = freeze_risk()
        for seed in TEST:
            for case in cases(seed):
                run(case,seed,"native",300)
                run(case,seed,"continue",300)
                run(case,seed,"revised",300,frozen,("continue",))
        print("PRIMARY COMPLETED", count(), flush=True)
        for seed in TEST:
            for case in cases(seed):
                run(case,seed,"risk",300,risk,("continue","revised"))
        print("RISK COMPLETED", count(), flush=True)
        for seed in TEST:
            for case in cases(seed):
                other = ["fitted_q","rule"]
                if (seed + int(case == "stale")) % 2:
                    other.reverse()
                for arm in other:
                    run(case,seed,arm,300,frozen,("continue","revised",*(n for n in other if n != arm)))
        print("ALL COMPLETED", count(), flush=True)


if __name__ == "__main__":
    main()
