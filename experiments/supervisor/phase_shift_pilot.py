"""Training-only native CaP-X pilot with a shared stochastic prefix until the first close."""

import argparse
import fcntl
from functools import wraps
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from . import binary_comparison as batch
from .checkpoint import physics_state
from .hook import MOTIONS, resolved_call
from .pilot import environment, save
from .sequential_study import StudyArm

ROOT = Path(__file__).with_name("phase_shift_training_results")
BATCHES = {"discovery": (60, 61, 62, 63), "replication": (64, 65, 66, 67)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def image_digest(low):
    camera = low.get_camera_observation()["robot0_robotview"]
    h = sha256()
    for value in (camera["images"]["rgb"], camera["images"]["depth"], camera["intrinsics"], camera["pose_mat"]):
        a = np.asarray(value)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def snapshot(low):
    return dict(image=image_digest(low), state=physics_state(low), step=low._sim_step_count)


def edit_target(low, seed, shifted):
    env = low.robosuite_env
    sim = env.sim
    joint = env.cubeB.joints[0]
    pose = sim.data.get_joint_qpos(joint).copy()
    before = pose[:3].copy()
    angle = np.random.default_rng(seed - 1).uniform(0, 2*np.pi)
    xy = .06 * np.array([np.cos(angle), np.sin(angle)]) if shifted else np.zeros(2)
    if shifted:
        rotation = sim.data.body_xmat[env.cubeB_body_id].reshape(3,3)
        margin = np.asarray(env.table_full_size)[:2]/2 - (np.abs(rotation) @ np.asarray(env.cubeB.size))[:2]
        require(np.all(margin > 0), "Green cube does not fit on the table")
        center = np.asarray(env.table_offset)[:2]
        pose[:2] = np.clip(pose[:2]+xy, center-margin, center+margin)
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
    return dict(requested_xy=xy.tolist(), actual_xy=(pose[:2]-before[:2]).tolist(),
                before_xyz=before.tolist(), after_xyz=pose[:3].tolist())


class PhaseScene:
    config_case = "ordinary"  # Identical upstream factory, task and feedback prompt for both arms.

    def __init__(self, case, seed, ordinary=None, native=None):
        self.case, self.seed = case, seed
        self.ordinary, self.native = ordinary, native
        self.paired_episode = None
        self.counts = {"perception": 0, "turns": 0}
        self.event = None
        self.invalid = None
        self.prefix_motions = []
        self.audit_snapshot_s = 0.

    def checked(self, function, *args):
        try:
            return function(*args)
        except Exception as exc:
            self.invalid = f"{type(exc).__name__}: {exc}"
            raise

    def environment(self, case, seed):
        require((case, seed) == (self.case, self.seed), "Phase scene/episode mismatch")
        env = environment(self.config_case, seed)
        api = env._apis["FrankaControlApi"]
        for name in MOTIONS:
            function = getattr(api, name, None)
            if function is not None:
                setattr(api, name, self.wrap_motion(name, function, env.low_level_env))
        return env

    def wrap_motion(self, name, function, low):
        @wraps(function)
        def execute(*args, **kwargs):
            if self.event is not None:
                return function(*args, **kwargs)
            call = resolved_call(name, function, args, kwargs)
            entry = dict(name=name, arguments=call.arguments, before=physics_state(low), step=low._sim_step_count)
            self.prefix_motions.append(entry)
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                entry.update(error=f"{type(exc).__name__}: {exc}", after=physics_state(low))
                raise
            entry["after"] = physics_state(low)
            if name == "close_gripper":
                self.after_close(low)
            return result
        return execute

    def capture(self, low):
        start = monotonic()
        result = snapshot(low)
        self.audit_snapshot_s += monotonic() - start
        return result

    def query_index(self, kind, fields, counts, low):
        # The upstream sandbox can turn tool exceptions into execution feedback.
        # Latch an audit failure so it cannot lead to a paid request or saved trial.
        require(self.invalid is None, self.invalid)
        self.counts = counts
        try:
            if self.event is None and self.ordinary is not None:
                maximum = self.ordinary["counts"][kind]
                require(counts[kind] < maximum, "Extra service call before the paired first close")
            fields["scene_input"] = self.capture(low)
        except Exception as exc:
            self.invalid = str(exc)
            raise
        return counts[kind]

    def after_close(self, low):
        require(self.invalid is None, self.invalid)
        if self.event is not None:
            return
        try:
            before = self.capture(low)
            counts = dict(self.counts)
            terminal = bool(low.task_completed())
            record = dict(before=before, counts=counts, terminal_at_close=terminal, prefix_motions=list(self.prefix_motions))
            for reference in (self.ordinary, self.native):
                if reference is not None:
                    require(reference.get("before") == before and reference["counts"] == counts
                            and reference["terminal_at_close"] == terminal and reference["prefix_motions"] == self.prefix_motions, "First close history or state differs")
            if not terminal:
                record.update(edit_target(low, self.seed, self.case == "shifted"))
            record["after"] = self.capture(low)
            record["status"] = "terminal_at_close" if terminal else ("applied" if self.case == "shifted" else "ordinary")
            if self.native is not None:
                require(record == self.native, "Within-condition event differs")
            self.event = record
        except Exception as exc:
            self.invalid = str(exc)
            raise

    def finish(self, row, tape):
        require(self.invalid is None, self.invalid)
        if self.event is None:
            self.event = dict(status="no_returned_close", prefix_motions=list(self.prefix_motions), counts={k:len(v) for k,v in tape.items()})
            for ref in (self.native, self.ordinary):
                if ref is not None:
                    require(self.event == ref, "Expected first close or evidence of unmatched service calls")
        row["phase_event"] = self.event
        row["audit_snapshot_s"] = self.audit_snapshot_s
        if self.paired_episode is not None:
            ordinary = self.paired_episode
            for key in ("initial_id", "initial_program", "start"):
                require(row[key] == ordinary[key], f"Starting {key} changed")
            if self.event["status"] == "no_returned_close":
                require(row["final_state"] == ordinary["final_state"], "State diverged without an event")

        index = self.event["counts"]["perception"]
        readings = [(i, s) for i,s in enumerate(tape["perception"])
                    if s["name"] == "get_object_pose" and "green" in s["arguments"].get("object_name","").lower()]
        def describe(reading):
            i, s = reading
            return dict(index=i, step=s["step"], valid=s["error"] is None)
        row["green_readings"] = dict(before=[describe(x) for x in readings if x[0]<index],
                                     after=[describe(x) for x in readings if x[0]>=index])


    def verify_programs(self, row, blocks):
        from capx.utils.launch_utils import _extract_code, _parse_multi_turn_decision
        programs = []
        for i, turn in enumerate(row["turns"]):
            raw = batch.read(ROOT / "generations" / f"{turn['key']}-{turn['request']}.json")
            require(raw["sha256"] == turn["request"] and raw["reply"]["id"] == turn["id"]
                    and raw["seconds"] == turn["seconds"], "Response provenance differs")
            text = raw["reply"]["choices"][0]["message"]["content"]
            choice, body = _parse_multi_turn_decision(text) if i else ("regenerate", text)
            programs.append(None if choice == "finish" else "\n".join(_extract_code(body)))
        require(programs[0] == row["initial_program"], "Initial program differs from planner response")
        if row["arm"] == "native":
            all_code = [code for code in programs if code is not None]
            require(blocks == all_code[:len(blocks)], "Executed native code differs from planner response")
            row["executed_programs"] = blocks
        else:
            require([plan["program"] for plan in row["plans"]] == programs, "Supervised program differs from planner response")


def pair_native_prefix(destination, source_tape, event):
    """Populate only inputs observed before the ordinary close, including on resume."""
    prefix = {kind:rows[:event["counts"][kind]] for kind,rows in source_tape.items()}
    for kind,rows in prefix.items():
        require(len(rows) == event["counts"][kind], "Source event exceeds its recorded tape")
    old = batch.read(destination)
    if old is None:
        save(destination, prefix)
    else:
        for kind,rows in prefix.items():
            require(old[kind][:len(rows)] == rows, "Shifted tape differs from ordinary before close")


def match_public_observations(observed, reference):
    """Match the decision inputs, retaining both wall-clock ages of an occluded estimate."""
    cubes = dict(observed["cubes"])
    differences = {}
    for color, cube in cubes.items():
        old = reference["cubes"].get(color)
        if old is None or cube["visible"] or not cube["estimate_valid"]:
            continue
        age, prior_age = cube["age_s"], old["age_s"]
        if age is None or prior_age is None:
            continue  # The final comparison checks age availability exactly.
        require(all(type(x) in (float, int) and np.isfinite(x) and x >= 0 for x in (age, prior_age)),
                "Invalid elapsed camera age")
        if age != prior_age:
            differences[color] = dict(observed_s=age, reference_s=prior_age)
            cubes[color] = dict(cube, age_s=prior_age)
    require(dict(observed, cubes=cubes) == reference, "Public observations differ before fork")
    return differences


class PhaseArm(StudyArm):
    output = ROOT

    def __init__(self, case, seed, arm, source, draw):
        super().__init__(case, seed, arm, source)
        self.draw = draw
        self.reference_arm = source
        self.age_differences = []
        self.fresh_suffix = False

    def decide(self, z, low, tape, counts, credit):
        n = len(self.carries)
        if self.agree and self.source["decisions"]:
            index = len(self.credits)
            differences = match_public_observations(z, self.source["decisions"][index]["observation"])
            if differences:
                self.age_differences.append(dict(decision_index=index, cubes=differences))
        action = super().decide(z, low, tape, counts, credit)
        if self.draw and n == 0 and self.carries:
            self.fresh_suffix = True
            self.agree = False
        return action


    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        row["prefix_age_comparison"] = dict(reference_arm=self.reference_arm, differences=self.age_differences)


def run(case, seed, arm, limit, source="continue", draw=0):
    key = f"{case}-{seed}-{arm}" + (f"-draw-{draw}" if draw else "")
    result_path = ROOT / f"{key}.json"
    if result_path.exists():
        return batch.read(result_path)
    ordinary = batch.read(ROOT / f"ordinary-{seed}-native.json") if case == "shifted" else None
    if case == "shifted":
        require(ordinary is not None, "Run ordinary native first")
    native = batch.read(ROOT / f"{case}-{seed}-native.json") if arm != "native" else None
    scene = PhaseScene(case, seed, ordinary["phase_event"] if ordinary else None,
                       native["phase_event"] if native else None)
    if arm == "native" and ordinary is not None:
        scene.paired_episode = ordinary
        tape = batch.read(ROOT / f"ordinary-{seed}-native-tape.json")
        pair_native_prefix(ROOT / f"{key}-tape.json", tape, ordinary["phase_event"])
    fork = None if arm == "native" else PhaseArm(case, seed, arm, source, draw)
    batch.episode(case, seed, arm, limit, archive=ROOT, fork=fork, scene=scene)
    return batch.read(result_path)


def collect(seeds, limit):
    repeat_symbols = set()
    for seed in seeds:
        for case in ("ordinary", "shifted"):
            run(case, seed, "native", limit)
            control = run(case, seed, "continue", limit, source="native")
            if not control["carries"]:
                continue
            first = run(case, seed, "first", limit)
            if len(first["carries"]) > 1:
                run(case, seed, "twice", limit, source="first")
            symbol = control["carries"][0]["symbol"]
            if symbol in (0, 1) and symbol not in repeat_symbols:
                repeat_symbols.add(symbol)
                for arm in ("continue", "first"):
                    run(case, seed, arm, limit, draw=1)


def remaining_capacity(directory):
    """Preserve the frozen main-study allocation while it is still collecting."""
    primary = directory / "sequential_results"
    used = len(list((primary / "generations").glob("*.json")))
    repeats = len(list((directory / "paired_transport_results" / "generations").glob("*-draw-*-turn-*.json")))
    if (primary / "test-summary.json").exists():
        primary_ceiling = used
    else:
        freeze = batch.read(primary / "training_freeze.json", {})
        primary_ceiling = max(used, freeze.get("training_reservations", 90) + 130)
    return max(0, 240 - repeats - primary_ceiling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=BATCHES, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Absolute fresh reservation ceiling for this separate bank")
    args = parser.parse_args()
    require(args.limit >= 0, "Negative reservation limit")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.limit <= remaining_capacity(ROOT.parent), "Requested pilot limit exceeds unallocated calls")
        manifest = ROOT / f"{args.batch}-manifest.json"
        config = dict(seeds=list(BATCHES[args.batch]), shift_m=.06, event="first_returned_close", condition_order=["ordinary","shifted"],
                      planner="google/gemini-3.1-pro-preview", temperature=1.0, max_tokens=20480, time_reference_s=138.29)
        if manifest.exists():
            require(batch.read(manifest) == config, "Phase batch configuration changed")
        else:
            save(manifest, config)
        collect(BATCHES[args.batch], args.limit)


if __name__ == "__main__":
    main()
