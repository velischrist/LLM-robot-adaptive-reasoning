"""Re-execute the nine no-interruption cases with QMDP, using exact cached responses."""
from unittest.mock import patch

from . import binary_comparison as batch
from . import final_qmdp as study
from .handoff_ablation import OUT, TEST_SEEDS, policy
from .pilot import save
from .target_recheck import physics

REPLAY = OUT / "remeasured"


class Replay(study.Arm):
    carry_handoff = True
    explain_interruption = True

    def decide(self, z, low, tape, counts, credit):
        self.low = low
        return super().decide(z, low, tape, counts, credit)

    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        assert self.agree and row["success"] == self.native["success"]
        assert row["turns"] == self.native["turns"] and row["final_state"] == self.native["final_state"]
        row.update(early_planner_prompt="carry_handoff", physical_endpoint=physics(self.low))


def main():
    REPLAY.mkdir(exist_ok=True, parents=True)
    records = []
    transport = batch.transport
    for seed in TEST_SEEDS:
        for case in ("ordinary", "stale"):
            source = study.read(study.completed(case, seed, "refit"))
            if any(t["stage"] == "supervisor" for t in source["turns"]):
                continue
            arm = Replay(case, seed, "remeasured", "refit")
            arm.public_policy = policy("qmdp")
            # Native render evidence, where needed, belongs to the source directory.
            def cache_only(key, url, **kwargs):
                assert kwargs["directory"] == study.ROOT
                return transport(key, url, **dict(kwargs, allow_submit=False, limit=0))

            arm.output = REPLAY
            with patch.object(batch, "transport", cache_only):
                batch.episode(case, seed, "remeasured", 0, fork=arm, archive=study.ROOT)
            row = study.read(REPLAY / f"{case}-{seed}-remeasured.json")
            records.append(dict(case=case, seed=seed, success=row["success"], seconds=row["total_s"],
                                native_s=arm.native["total_s"], terminal=arm.native["status"],
                                physics=row["physical_endpoint"]))
            save(REPLAY / "summary.json", records)
    assert len(records) == 9


if __name__ == "__main__":
    main()
