"""Measure physical stack status at each native block exit using archive-only replay."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from . import binary_comparison as batch
from .checkpoint import physics_state
from .expanded_supervisor import ORIGINAL, ROOT, TEST, TRAIN, read
from .pilot import save
from .sequential_study import StudyArm


class LabelArm(StudyArm):
    def __init__(self, directory, case, seed):
        self.output = directory
        super().__init__(case, seed, "continue", "continue")
        self.starts = {}
        self.boundaries = {}

    def sensors(self, env):
        self.low = env.low_level_env
        return super().sensors(env)

    def decide(self, z, low, tape, counts, credit):
        block = counts["turns"] - 1
        self.starts.setdefault(block, []).append(low._sim_step_count)
        return super().decide(z,low,tape,counts,credit)

    def record_boundary(self, block, low, reason):
        assert block not in self.boundaries
        self.boundaries[block] = dict(block=block, steps=self.starts.get(block, []),
                                      end_step=low._sim_step_count, stacked=bool(low.task_completed()),
                                      physics=physics_state(low), boundary=reason)

    def matched_console(self, low, view, index, stage):
        super().matched_console(low,view,index,stage)
        assert stage == "automatic"
        self.record_boundary(index-1, low, stage)

    def finish(self,row,trace,tape,credit):
        super().finish(row,trace,tape,credit)
        if row["status"] not in ("planner_finished","native_block_limit"):
            last = len(row["turns"])-1
            if last not in self.boundaries:
                self.record_boundary(last,self.low,row["status"])
        assert set(self.starts).issubset(self.boundaries)
        for a,b in zip(row["decisions"],self.source["decisions"],strict=True):
            assert a["choice"] == b["choice"] == "continue"
            for k in ("pending","gripper","previous_call","previous_call_returned","delta","delta_valid"):
                assert a["observation"][k] == b["observation"][k]
            for color in ("red","green"):
                for k in ("xyz","visible","estimate_valid"):
                    assert a["observation"]["cubes"][color][k] == b["observation"]["cubes"][color][k]
        assert row["success"] == self.source["success"] and row["status"] == self.source["status"]
        assert row["final_state"] == self.source["final_state"] and row["turns"] == self.source["turns"]
        assert sorted(self.boundaries) == list(range(len(self.boundaries)))
        assert all(all(s <= b["end_step"] for s in b["steps"]) for b in self.boundaries.values())


def annotate(seed,case,directory):
    label = ROOT / "block-labels" / f"{case}-{seed}.json"
    if label.exists() or not (directory / f"{case}-{seed}-continue.json").exists():
        return
    arm = LabelArm(directory,case,seed)
    with TemporaryDirectory() as temp:
        arm.output = Path(temp)
        # StudyArm's certified native frames stay relative to its output directory.
        frames = directory/"verified-feedback-frames"
        if frames.exists():
            (arm.output/frames.name).symlink_to(frames)
        batch.episode(case,seed,"continue",0,fork=arm,archive=directory)
    save(label,dict(initial_id=arm.source["initial_id"],final_state=arm.source["final_state"],
                    blocks=list(arm.boundaries.values())))


def collect(split):
    (ROOT/"block-labels").mkdir(exist_ok=True)
    seeds = (*range(40,44), *TRAIN) if split=="train" else TEST
    for seed in seeds:
        for case in ("ordinary","stale"):
            annotate(seed,case,ORIGINAL if seed < 44 else ROOT)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("train","test"))
    collect(parser.parse_args().split)
