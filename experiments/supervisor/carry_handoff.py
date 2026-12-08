"""One frozen public-context handoff, three matched early interventions."""
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from . import binary_comparison as batch
from . import final_qmdp as study
from .gemini import carry_recovery_notice
from .opportunity_pilot import StudyBudget
from .pilot import digest, save
from .target_recheck import SEEDS, physics

OUT = Path(__file__).with_name("carry_handoff_results")
LIMIT = 18


class Arm(study.Arm):
    carry_handoff = True
    explain_interruption = True

    def decide(self, z, low, tape, counts, credit):
        self.low = low
        self.counts = counts
        return super().decide(z, low, tape, counts, credit)

    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        row["early_planner_prompt"] = "carry_bindings" if self.include_live_bindings else "carry_handoff"


def run(seed, layout_limit, *, bindings=False):
    arm = "bindings" if bindings else "handoff"
    key = f"stale-{seed}-{arm}"
    if (OUT / f"{key}.json").exists():
        return
    original = study.read(study.completed("stale", seed, "refit"))
    (early,) = [t for t in original["turns"] if t["stage"] == "supervisor"]
    fork = Arm("stale", seed, arm, "continue")
    fork.include_live_bindings = bindings
    fork.output = OUT
    # Match the recorded QMDP decision, then let native feedback run.
    (index,) = [i for i, d in enumerate(original["decisions"]) if d["choice"] == "replan"]
    fork.public_policy = study.controller(index=index)
    native_planner, transport = batch.replacement_planner, batch.transport
    blocks = []
    notice = None

    def checked(name, url, **kwargs):
        if kwargs["directory"] == study.ROOT:
            return transport(name, url, **dict(kwargs, allow_submit=False, limit=0))
        assert kwargs["directory"] == OUT and name.startswith(key + "-turn-")
        payload = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        signature = digest(payload)
        if name == key + "-turn-1":
            assert fork.carries == original["carries"][:1] and notice
            old = deepcopy(payload)
            removed = 0
            for message in old["messages"]:
                if isinstance(message["content"], str):
                    removed += message["content"].count("\n" + notice)
                    message["content"] = message["content"].replace("\n" + notice, "")
                else:
                    for part in message["content"]:
                        if part["type"] == "text":
                            removed += part["text"].count("\n" + notice)
                            part["text"] = part["text"].replace("\n" + notice, "")
            assert removed == 1 and digest(old) == early["request"]
            save(OUT / f"{key}-context.json", dict(notice=notice, request=signature, original=early["request"]))
        folder = OUT / "generations"
        if not (folder / f"{name}-{signature}.json").exists() and len(list(folder.glob(key + "-*.json"))) >= layout_limit:
            raise StudyBudget("Per-layout allocation reached")
        return transport(name, url, **dict(kwargs, limit=LIMIT))

    def planner(env, **kwargs):
        inner = native_planner(env, **kwargs)
        def step(action, checkpoint, view):
            nonlocal notice
            if checkpoint.pending is not None:
                notice = carry_recovery_notice(view)
            blocks.append(dict(early=checkpoint.pending is not None, counts=dict(fork.counts),
                               exit_reason=checkpoint.exit_reason, **physics(fork.low)))
            save(OUT / f"{key}-blocks.json", blocks)
            return inner(action, checkpoint, view)
        return step

    with patch.object(batch, "transport", checked), patch.object(batch, "replacement_planner", planner):
        batch.episode("stale", seed, arm, LIMIT, archive=study.ROOT, fork=fork)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings", action="store_true")
    bindings = parser.parse_args().bindings
    OUT.mkdir(exist_ok=True)
    for allocation in ((1, 3, LIMIT) if bindings else (6, LIMIT)):
        for seed in SEEDS:
            try:
                run(seed, allocation, bindings=bindings)
            except StudyBudget as ex:
                print(seed, ex, flush=True)
