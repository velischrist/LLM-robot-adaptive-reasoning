"""Collect matched native-program transport decisions for the CS238 supervisor study."""

import argparse
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from hashlib import sha256
from math import dist
from pathlib import Path

from . import binary_comparison as batch
from .camera_rule import CameraRule
from .checkpoint import physics_state
from .pilot import digest
from .trajectory import read_sensors

ROOT = Path(__file__).with_name("sequential_results")


class TransportObservation:
    def __init__(self):
        self.awaiting_carry = False

    def symbol(self, z):
        previous = z["previous_call"]["tool"]
        if previous in ("open_gripper", "close_gripper"):
            self.awaiting_carry = previous == "close_gripper" and z["previous_call_returned"]
        pending, grip = z["pending"], z["gripper"]
        if not (self.awaiting_carry and pending["tool"] == "goto_pose" and grip["valid"] and pending["pose_args_valid"]):
            return None
        hand, target = grip["xyz"], pending["xyz"]
        if dist(hand[:2], target[:2]) < .04:
            return None
        self.awaiting_carry = False
        red, green = (z["cubes"][c] for c in ("red", "green"))
        if not (red["visible"] and green["visible"]):
            return 2
        projected = [red["xyz"][i] + target[i] - hand[i] for i in (0, 1)]
        return int(dist(projected, green["xyz"][:2]) >= .035)


class StudyArm:
    output = ROOT

    def __init__(self, case, seed, arm, reference, policy=None):
        self.arm = arm
        self.policy = policy
        self.public_policy = None
        self.label = f"{case}-{seed}"
        self.native = batch.read(self.output / f"{self.label}-native.json")
        self.source = batch.read(self.output / f"{self.label}-{reference}.json")
        self.reference = batch.read(self.output / f"{self.label}-{reference}-tape.json")
        if self.native is None or self.source is None or self.reference is None:
            raise ValueError(f"Missing paired reference {self.label}-{reference}")
        self.consoles = batch.read(self.output / f"{self.label}-native-console.json", {})
        self.frames = batch.read(self.output / f"{self.label}-native-frames.json", {})
        self.collector = TransportObservation()
        self.rule = CameraRule()
        self.credits = []
        self.carries = []
        self.agree = True

    def verify_initial(self, start, code, turn):
        assert (start, code, turn) == (self.native["start"], self.native["initial_program"], self.native["turns"][0])

    def matched_console(self, low, view, index, stage):
        if stage != "automatic" or index >= len(self.reference["turns"]):
            return
        entry = self.consoles.get(self.reference["turns"][index]["request"])
        if entry is None:
            return
        block = view["native_block"]
        assert physics_state(low) == entry["state"]
        assert block["stdout"] == entry["stdout"]
        assert block["stderr"].strip().splitlines()[-1] == entry["stderr"].strip().splitlines()[-1]
        block["stderr"] = entry["stderr"]  # The entire resulting request still must match its archived hash.

    @contextmanager
    def matched_frame(self, env, index, stage):
        rows = self.reference["turns"]
        evidence = self.frames.get(rows[index]["request"]) if stage == "automatic" and index < len(rows) else None
        if evidence is None:
            yield
            return
        render = env.render
        def verified_render(*args, **kwargs):
            rgb = render(*args, **kwargs)
            low = env.low_level_env
            assert physics_state(low) == evidence["state"] and low._sim_step_count == evidence["step"]
            signature = sha256(rgb.tobytes()).hexdigest()
            if signature == evidence["native_rgb_sha256"]:
                return rgb
            assert signature == evidence["replay_rgb_sha256"]
            original = np.load(self.output / evidence["native_frame"], allow_pickle=False)
            assert sha256(original.tobytes()).hexdigest() == evidence["native_rgb_sha256"]
            return original
        with patch.object(env, "render", verified_render):
            yield

    def sensors(self, env):
        cam, grip = read_sensors(env)
        self.rgb = cam["images"]["rgb"]
        return cam, grip

    def reference_choice(self):
        decisions = self.source["decisions"]
        return decisions[len(self.credits) - 1]["choice"] if decisions else "continue"

    def decide(self, z, low, tape, counts, credit):
        i = len(self.credits)
        self.credits.append(sum(credit.values()))
        symbol = self.collector.symbol(z)
        action = self.rule(z) if self.arm == "rule" else "continue"
        if symbol is not None:
            witness = dict(index=i, symbol=symbol, step=low._sim_step_count, state=physics_state(low),
                           image=sha256(self.rgb.tobytes()).hexdigest(), pending=z["pending"], counts=dict(counts))
            if self.agree and "carries" in self.source:
                source_witness = self.source["carries"][len(self.carries)]
                assert witness == source_witness, (self.label, i, {k: (source_witness[k], v)
                    for k, v in witness.items() if v != source_witness[k]})
            self.carries.append(witness)
            n = len(self.carries)
            if self.arm in ("first", "twice"):
                action = "replan" if n == 1 or (self.arm == "twice" and n == 2) else "continue"
            if self.policy is not None:
                action = self.policy(symbol)
        if self.public_policy is not None:
            action = self.public_policy(z)
        if self.agree and self.reference_choice() != action:
            self.agree = False
        return action

    def finish(self, row, trace, tape, credit):
        assert len(row["decisions"]) == len(self.credits)
        if self.agree:
            assert tape == self.reference and row["final_state"] == self.source["final_state"]
        snapshots = self.credits + [sum(credit.values())]
        for i, d in enumerate(row["decisions"]):
            d["charged_s"] = d["dt_ns"] / 1e9 + snapshots[i+1] - snapshots[i]
        row.update(carries=self.carries, plans=trace["plans"],
                   predecision_s=row["total_s"] - sum(d["charged_s"] for d in row["decisions"]))


def run(case, seed, arm, limit, reference=None, policy=None):
    if arm == "native":
        batch.episode(case, seed, arm, limit, archive=ROOT)
    else:
        if reference is None:
            reference = {"continue": "native", "twice": "first"}.get(arm, "continue")
        fork = StudyArm(case, seed, arm, reference, policy)
        batch.episode(case, seed, arm, limit, fork=fork, archive=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--stage", choices=("training", "native"), required=True)
    parser.add_argument("--limit", type=int, default=0, help="Cumulative reservations in this study bank")
    args = parser.parse_args()
    for seed in args.seeds:
        for case in (("ordinary","stale") if seed % 2 == 0 else ("stale","ordinary")):
            run(case, seed, "native", args.limit)
            run(case, seed, "continue", args.limit)
            if args.stage == "training":
                control = batch.read(ROOT / f"{case}-{seed}-continue.json")
                if control["carries"]:
                    run(case, seed, "first", args.limit)
                    first = batch.read(ROOT / f"{case}-{seed}-first.json")
                    if len(first["carries"]) >= 2:
                        run(case, seed, "twice", args.limit)


if __name__ == "__main__":
    main()
