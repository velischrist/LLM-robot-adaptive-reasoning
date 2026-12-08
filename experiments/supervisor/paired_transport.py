"""Branch the archived shifted layouts 34 and 38 before their first post-close transport."""

import argparse
from hashlib import sha256
from pathlib import Path

from . import binary_comparison as batch
from .checkpoint import physics_state
from .pilot import digest
from .trajectory import read_sensors


class TransportFork:
    output = Path(__file__).with_name("paired_transport_results")
    index = 3

    def __init__(self, seed, arm, draw=0):
        self.draw = draw
        self.arm = arm
        self.key = f"stale-{seed}"
        self.original = batch.read(batch.OUT / f"{self.key}-rule.json")
        self.native = batch.read(batch.OUT / f"{self.key}-native.json")
        self.reference = batch.read(batch.OUT / f"{self.key}-rule-tape.json")
        assert self.original["first_divergence"] is None
        assert self.original["final_state"] == self.native["final_state"]
        assert self.reference == batch.read(batch.OUT / f"{self.key}-native-tape.json")
        self.control = batch.read(self.output / f"{self.key}-continue.json")
        if (arm == "replan" or draw) and self.control is None:
            raise ValueError("Run the archive-only Continue replay first")
        self.seen = 0
        self.witness = None
        self.rgb = None

    def verify_initial(self, start, code, turn):
        assert start == self.native["start"]
        assert code == self.native["initial_program"]
        assert turn == self.native["turns"][0]

    def sensors(self, env):
        camera, gripper = read_sensors(env)
        self.rgb = camera["images"]["rgb"]
        return camera, gripper

    def decide(self, z, low, tape, counts, credit):
        i = self.seen
        self.seen += 1
        if i > self.index:
            return "continue"
        archived = self.original["decisions"][i]
        assert archived["observation"] == z and archived["choice"] == "continue", (self.key, i)
        if i == self.index:
            assert z["pending"]["tool"] == "goto_pose" and z["previous_call"]["tool"] == "close_gripper"
            for kind, n in counts.items():
                assert tape[kind][:n] == self.reference[kind][:n]
            self.witness = dict(index=i, step=low._sim_step_count, state=physics_state(low),
                                rgb_sha256=sha256(self.rgb.tobytes()).hexdigest(),
                                observation_sha256=digest(z), pending=z["pending"], counts=dict(counts),
                                prefix_sha256=digest({k: tape[k][:n] for k, n in counts.items()}))
            self.prefix_credit = sum(credit.values())
            if self.arm == "replan" or self.draw:
                assert self.witness == self.control["fork"], self.key
                return self.arm
        return "continue"

    def finish(self, row, trace, tape, credit):
        assert self.witness is not None
        prefix_rows = self.original["decisions"][:self.index]
        assert [d["motions"] for d in trace["decisions"][:self.index]] == [d["motions"] for d in prefix_rows]
        if self.arm == "continue" and not self.draw:
            assert tape == self.reference and row["turns"] == self.native["turns"]
            assert row["final_state"] == self.native["final_state"] and row["success"] == self.native["success"]
        else:
            assert trace["decisions"][self.index]["choice"] == self.arm
            assert sum(t["stage"] == "supervisor" for t in row["turns"]) == int(self.arm == "replan")
        remaining = sum(d["dt_ns"] for d in trace["decisions"][self.index:]) / 1e9
        remaining += sum(credit.values()) - self.prefix_credit
        row.update(draw=self.draw, fork=self.witness, from_decision_s=remaining, predecision_s=row["total_s"] - remaining,
                   archived_native_total_s=self.native["total_s"], prefix_replay_credit_s=self.prefix_credit,
                   plans=trace["plans"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(34, 38))
    parser.add_argument("--draw", type=int, default=0, help="Positive number requests a fresh continuation after the verified fork for either action")
    parser.add_argument("--arm", choices=("continue", "replan"))
    parser.add_argument("--limit", type=int, default=0, help="Maximum fresh generation reservations across both layouts")
    args = parser.parse_args()
    if args.draw < 0:
        parser.error("--draw must be nonnegative")
    for seed in ((args.seed,) if args.seed is not None else (34, 38)):
        for arm in ((args.arm,) if args.arm else ("continue", "replan")):
            fork = TransportFork(seed, arm, args.draw)
            batch.episode("stale", seed, arm, args.limit, fork=fork)


if __name__ == "__main__":
    main()
