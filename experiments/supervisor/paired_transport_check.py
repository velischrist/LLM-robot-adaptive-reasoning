"""Measure the physical grasp at each verified transport fork by local prefix replay."""

from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory

from . import binary_comparison as batch
from .paired_transport import TransportFork
from .pilot import save


class ForkMeasured(Exception):
    pass


class GraspCheck(TransportFork):
    def decide(self, z, low, tape, counts, credit):
        action = super().decide(z, low, tape, counts, credit)
        if self.witness is None:
            return action
        assert self.witness == self.control["fork"]
        sim = low.robosuite_env
        cubes = low.get_observation()["cube_poses"]
        self.measurement = dict(
            step=self.witness["step"], state=self.witness["state"],
            red_grasped=bool(sim._check_grasp(gripper=sim.robots[0].gripper, object_geoms=sim.cubeA)),
            cube_separation_xy_cm=100 * dist(cubes["primary"][:2], cubes["secondary"][:2]),
            physical_stack=bool(low.task_completed()),
        )
        raise ForkMeasured


def main():
    rows = {}
    for seed in (34, 38):
        probe = GraspCheck(seed, "continue")
        with TemporaryDirectory() as temp:
            probe.output = Path(temp)
            try:
                batch.episode("stale", seed, "continue", 0, fork=probe)
            except ForkMeasured:
                rows[seed] = probe.measurement
            else:
                raise RuntimeError(f"Missed transport fork on layout {seed}")
    save(TransportFork.output / "grasp-check.json", rows)
    print(rows)


if __name__ == "__main__":
    main()
