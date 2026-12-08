"""Explore early repairs after the nine Continue-only native episodes."""

import json

from .opportunity_audit import candidates
from .opportunity_branch import run as branch
from .opportunity_pilot import ROOT, run


def main():
    for seed in (7, 8, 9):
        run("compound", seed, first_block=True)
    for action in ("quick_fix", "replan"):
        branch("stale", 8, 4, action)
    for seed in (7, 8, 9):
        log = json.loads((ROOT / f"compound-first-{seed}.json").read_text())
        # Select the first visible failed grasp in layout order. A matched
        # initial native program and the simulator establish the test setup.
        eligible = [a for a in candidates(log) if {"empty lift", "grasped object left behind"}.intersection(a["flags"])]
        if eligible:
            branch("compound", seed, eligible[0]["index"], "mixed")
            return


if __name__ == "__main__":
    main()
