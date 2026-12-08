"""Offline mechanical control for the already-released stack on target-recheck layout 805."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import binary_comparison as batch
from . import final_qmdp as study
from .pilot import save
from .target_recheck import OUT, MatchedArm, physics


class Scored(BaseException):
    """Stop before CaP-X requests any further feedback."""


def main():
    key = "stale-805-recheck"
    original = study.read(OUT / f"{key}.json")
    physical = study.read(OUT / f"{key}-physical.json")
    before = next(x for x in physical["motions"] if x["tool"] == "home_pose" and x["stacked"])
    after = physical["feedback"][1]
    assert before["step"] < after["step"] and not after["stacked"]
    tape = study.read(OUT / f"{key}-tape.json")
    result = {}
    fork = MatchedArm("stale", 805, "recheck", "continue")
    fork.public_policy = study.controller(index=original["carries"][0]["index"])
    fork.motion_states = []
    decide = fork.decide

    def observe(z, low, recorded, counts, credit):
        action = decide(z, low, recorded, counts, credit)
        if low._sim_step_count == before["step"]:
            assert z["pending"]["tool"] == "home_pose" and action == "continue"
            assert fork.motion_states[-1] == before
            assert recorded["turns"][:counts["turns"]] == original["turns"][:2]
            samples = []
            for _ in range(after["step"] - before["step"]):
                low._step_once()  # Maintain the current joint and open-gripper commands.
                samples.append(physics(low))
            assert samples[-1]["step"] == after["step"]
            result.update(before=before, home=after, hold=samples[-1],
                          hold_stacked_steps=sum(x["stacked"] for x in samples), steps=len(samples))
            raise Scored
        return action

    fork.decide = observe
    old_transport = batch.transport
    def cached(name, url, **kwargs):
        return old_transport(name, url, **dict(kwargs, allow_submit=False, limit=0))

    with TemporaryDirectory() as work:
        tmp = Path(work)
        fork.output = tmp
        save(tmp / f"{key}-tape.json", tape)
        (tmp / "generations").symlink_to(OUT / "generations")
        with patch.object(batch, "transport", cached):
            try:
                batch.episode("stale", 805, "recheck", 0, archive=study.ROOT, fork=fork)
            except Scored:
                pass
    assert result
    save(OUT / "release-stability-805.json", result)


if __name__ == "__main__":
    main()
